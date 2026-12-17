"""Gate for the fixed-TMT0 block (W-C3, Phase 2 Wave 1).

Covers what the arm exists for:

- prev-layer input: the state consumes the block's input - the previous
  layer's output - so layer 2 is not a function of the raw input only
  (unified plan §1.1);
- log-spaced multi-timescale decay init (F2), ratios asserted;
- decay logits tagged wd-exempt via the param-role taxonomy (F3);
- trace-vs-BPTT parity, reported SPLIT: within-layer exactness (gated,
  rel-err <= 1e-6 or cosine ~ 1.0) and end-to-end error (documented, the
  priced trade-off of F7). Both numbers are emitted as warnings so they
  appear in the pytest output even at -q.

torch is not a repo dependency: the torch tests run when torch is importable
(or $TMT_TORCH_SITE points at an offline torch site-packages) and skip
otherwise. The pure-Python half-life grid test always runs.
"""

from __future__ import annotations

import math
import warnings

import pytest

from tmt3.core import tmt0_block
from tmt3.core.param_roles import ROLES, build_optimizer, tag_parameters
from tmt3.core.tmt0_block import DEFAULT_HALFLIVES, TMT0Block, TMT0State
from tmt3.train.pretrain import _block_role_map

TORCH = tmt0_block.torch
requires_torch = pytest.mark.skipif(
    TORCH is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _to_double(block):
    """Run the block in FP64 so the parity comparison is not rounding-limited."""
    for p in block.parameters():
        p.data = p.data.double()


def _zero_grads(block):
    for p in block.parameters():
        p.grad = None


def _rel_err(got, exact):
    """(relative L2 error, cosine) of two gradient vectors."""
    torch = TORCH
    got = got.detach().double()
    exact = exact.detach().double()
    rel = float((got - exact).norm() / (exact.norm() + 1e-30))
    cos = float(torch.dot(got, exact) / (got.norm() * exact.norm() + 1e-30))
    return rel, cos


def _report(label, rel, cos):
    line = f"TMT0 parity {label}: rel-err {rel:.3e}  cosine {cos:.9f}"
    print(line)
    warnings.warn(line, stacklevel=2)


def _is_same(tensor, other):
    return any(p is tensor for p in other)


# ---------------------------------------------------------------------------
# F2: log-spaced half-life init (pure Python grid)
# ---------------------------------------------------------------------------
def test_halflife_grid_is_log_spaced():
    hs = tmt0_block.half_life_grid(64, DEFAULT_HALFLIVES)
    assert len(hs) == 64
    assert hs[0] == pytest.approx(1.0)
    assert hs[-1] == pytest.approx(128.0)
    ratios = [b / a for a, b in zip(hs, hs[1:])]
    # every consecutive ratio is the same => a geometric (log-spaced) grid
    assert ratios == pytest.approx([ratios[0]] * len(ratios), rel=1e-12)
    assert ratios[0] == pytest.approx(128.0 ** (1.0 / 63.0), rel=1e-12)
    assert all(b > a for a, b in zip(hs, hs[1:]))  # strictly increasing
    # a prior with exactly d_model entries is honoured verbatim
    assert tmt0_block.half_life_grid(8, DEFAULT_HALFLIVES) == [float(h) for h in DEFAULT_HALFLIVES]
    assert tmt0_block.half_life_grid(1, (1, 8)) == [1.0]  # no 1/(d_model-1)
    with pytest.raises(ValueError):
        tmt0_block.half_life_grid(8, (0, 1))
    with pytest.raises(ValueError):
        tmt0_block.half_life_grid(8, ())


# ---------------------------------------------------------------------------
# §1.1: the state is fed by the previous layer's output, not the raw input
# ---------------------------------------------------------------------------
@requires_torch
def test_prev_layer_input_drives_state():
    torch = TORCH
    torch.manual_seed(0)
    block = TMT0Block(d_model=8, n_heads=2, halflives=(1, 8))
    xa = torch.randn(2, 5, 8)
    xb = torch.randn(2, 5, 8)
    out_a, state_a = block.forward(xa)
    out_b, state_b = block.forward(xb)
    assert not torch.allclose(out_a, out_b)
    assert not torch.allclose(state_a.s, state_b.s)

    # the state is an integral of THIS input, not of a shared raw embedding:
    # a zero input can only decay the carried state, exactly a**T times.
    a = torch.sigmoid(block.decay)
    _, state_z = block.forward(torch.zeros_like(xa), TMT0State(state_a.s))
    assert torch.allclose(state_z.s, state_a.s * a**5, atol=1e-6, rtol=1e-6)


@requires_torch
def test_stacked_layers_see_previous_layer_output():
    torch = TORCH
    torch.manual_seed(0)
    layer1 = TMT0Block(d_model=8, halflives=(1, 8))
    layer2 = TMT0Block(d_model=8, halflives=(1, 8))
    raw = torch.randn(2, 4, 8)

    # same RAW input, different carried layer-1 state => different layer-1
    # output => different layer-2 state/output. A block integrating the raw
    # embedding (the §1.1 flaw) could not tell these apart at layer 2.
    _, warm_state = layer1.forward(torch.randn(2, 4, 8))
    h1_cold, _ = layer1.forward(raw)
    h1_warm, _ = layer1.forward(raw, warm_state)
    assert not torch.allclose(h1_cold, h1_warm)

    out_cold, state_cold = layer2.forward(h1_cold)
    out_warm, state_warm = layer2.forward(h1_warm)
    assert not torch.allclose(out_cold, out_warm)
    assert not torch.allclose(state_cold.s, state_warm.s)

    # and changing layer-1's input propagates to layer 2
    raw_b = raw.clone()
    raw_b[:, 1] += 1.0
    h1_b, _ = layer1.forward(raw_b)
    out_b, _ = layer2.forward(h1_b)
    assert not torch.allclose(out_cold, out_b)


@requires_torch
def test_state_carry_matches_full_sequence():
    torch = TORCH
    torch.manual_seed(0)
    block = TMT0Block(d_model=8, halflives=(1, 8))
    x = torch.randn(2, 6, 8)
    full, state_full = block.forward(x)
    head, state_head = block.forward(x[:, :4])
    tail, state_tail = block.forward(x[:, 4:], state_head)
    assert torch.allclose(torch.cat([head, tail], dim=1), full, atol=1e-6)
    assert torch.allclose(state_tail.s, state_full.s, atol=1e-6)
    # a fresh state is zeros
    state = block.init_state(2)
    assert state.s.shape == (2, 8)
    assert int(torch.count_nonzero(state.s)) == 0


# ---------------------------------------------------------------------------
# F2: the block's logit init round-trips to the log-spaced half-lives
# ---------------------------------------------------------------------------
@requires_torch
def test_halflife_init_round_trips():
    block = TMT0Block(d_model=64, halflives=(1, 128))
    hl = block.half_lives()
    assert hl.shape == (64,)
    assert float(hl[0]) == pytest.approx(1.0, rel=1e-5)
    assert float(hl[-1]) == pytest.approx(128.0, rel=1e-5)
    ratios = (hl[1:] / hl[:-1]).tolist()
    expected = 128.0 ** (1.0 / 63.0)
    for r in ratios:
        assert r == pytest.approx(expected, rel=1e-4)  # FP32 logits
    assert all(b > a for a, b in zip(hl.tolist(), hl[1:].tolist()))


# ---------------------------------------------------------------------------
# F3: decay logits are wd-exempt ("decay"); weights are not
# ---------------------------------------------------------------------------
@requires_torch
def test_parameter_roles_decay_wd_exempt():
    block = TMT0Block(d_model=16, halflives=(1, 8))
    roles = block.parameter_roles()
    assert tuple(roles) == ROLES  # every role key present, in taxonomy order
    assert _is_same(block.decay, roles["decay"])
    assert not _is_same(block.decay, roles["weight"])
    assert _is_same(block.W, roles["weight"])
    assert _is_same(block.ln_g, roles["weight"])
    assert _is_same(block.ln_b, roles["weight"])

    # every parameter tagged exactly once, and the object tag agrees
    tagged = [p for role in ROLES for p in roles[role]]
    params = block.parameters()
    assert len(tagged) == len(params)
    assert len({id(p) for p in tagged}) == len(tagged)
    for role in ROLES:
        for p in roles[role]:
            assert p.param_role == role
    assert block.decay.param_role == "decay"  # wd-exempt: non-"weight"
    assert block.W.param_role == "weight"

    # the optimizer groups follow the roles: decay is wd-exempt, weight decays
    optimizer = build_optimizer(tag_parameters(block), lr=1e-3, wd=0.1)
    groups = {group["role"]: group for group in optimizer.param_groups}
    assert groups["weight"]["weight_decay"] == 0.1
    assert groups["decay"]["weight_decay"] == 0.0
    assert any(block.decay is p for p in groups["decay"]["params"])
    assert all(block.decay is not p for p in groups["weight"]["params"])


@requires_torch
def test_param_roles_alias_and_no_defaults():
    block = TMT0Block(d_model=16, halflives=(1, 8))
    canonical = block.param_roles()
    alias = block.parameter_roles()
    assert tuple(canonical) == tuple(alias) == ROLES
    for role in ROLES:  # identical output: same parameters, same order
        assert [id(p) for p in canonical[role]] == [id(p) for p in alias[role]]

    # the frozen tagger succeeds and the trainer's bridge defaults nothing
    tagged = tag_parameters(block)
    assert {id(p) for role in ROLES for p in tagged[role]} == {
        id(p) for p in block.parameters()
    }
    bridged, defaulted = _block_role_map(block)
    assert defaulted == []
    for role in ROLES:
        assert [id(p) for p in bridged[role]] == [id(p) for p in canonical[role]]


@requires_torch
def test_missing_role_declaration_raises_untagged_error(monkeypatch):
    block = TMT0Block(d_model=16, halflives=(1, 8))
    # Drop one entry from the role map: decay is then untagged and must be
    # named in the error, never defaulted to "weight".
    tags = {k: v for k, v in TMT0Block.PARAM_ROLE_TAGS.items() if k != "decay"}
    monkeypatch.setattr(block, "PARAM_ROLE_TAGS", tags)
    with pytest.raises(ValueError, match="untagged parameter 'decay'"):
        block.param_roles()


# ---------------------------------------------------------------------------
# F7: trace vs BPTT - within-layer exactness (gated) and end-to-end (reported)
# ---------------------------------------------------------------------------
@requires_torch
def test_trace_vs_bptt_within_layer_exact():
    torch = TORCH
    torch.manual_seed(0)
    dim, steps, batch = 16, 12, 2
    block = TMT0Block(d_model=dim, n_heads=2, halflives=(1, 32))
    _to_double(block)
    x = torch.randn(batch, steps, dim, dtype=torch.float64, requires_grad=True)
    readout = torch.randn(batch, steps, dim, dtype=torch.float64)

    # exact BPTT through the recurrence
    out, _ = block.forward(x)
    (out * readout).sum().backward()
    exact = block.decay.grad.detach().clone()
    _zero_grads(block)

    # eligibility trace
    result = block.trace(x)
    trace_out, trace_state = result  # __iter__ mirrors forward's return
    assert trace_out.shape == out.shape
    assert isinstance(trace_state, TMT0State)
    got = result.backward(readout)["decay"]

    rel, cos = _rel_err(got, exact)
    _report("within-layer (single block)", rel, cos)
    assert rel <= 1e-6 or cos >= 1 - 1e-6, (
        f"within-layer trace must be exact: rel-err {rel:.3e}, cosine {cos:.9f}"
    )


@requires_torch
def test_trace_vs_bptt_end_to_end():
    torch = TORCH
    torch.manual_seed(1)
    dim, steps, batch = 16, 12, 2
    block1 = TMT0Block(d_model=dim, halflives=(1, 32))
    block2 = TMT0Block(d_model=dim, halflives=(1, 32))
    _to_double(block1)
    _to_double(block2)
    x = torch.randn(batch, steps, dim, dtype=torch.float64)
    readout = torch.randn(batch, steps, dim, dtype=torch.float64)

    # exact BPTT through the stack
    hidden, _ = block1.forward(x)
    out, _ = block2.forward(hidden)
    (out * readout).sum().backward()
    exact1 = block1.decay.grad.detach().clone()
    exact2 = block2.decay.grad.detach().clone()
    _zero_grads(block1)
    _zero_grads(block2)

    # trace pass: block 2's trace receives the exact dL/dout, block 1's the
    # trace-based dL/dout that block 2 returns
    trace1 = block1.trace(x)
    trace2 = block2.trace(trace1.out)
    grads2 = trace2.backward(readout)
    grads1 = trace1.backward(grads2["x"])

    # the LAST block keeps within-layer exactness inside the stack: its
    # readout-only gradient is the full one.
    rel2, cos2 = _rel_err(grads2["decay"], exact2)
    _report("end-to-end, last block (within-layer preserved)", rel2, cos2)
    # the FIRST block loses the cross-layer feedback chain (F7): the trace of
    # block 1 cannot rebuild block 2's state chain. Documented, not gated.
    rel1, cos1 = _rel_err(grads1["decay"], exact1)
    _report("end-to-end, first block (cross-layer feedback lost)", rel1, cos1)

    assert rel2 <= 1e-6 or cos2 >= 1 - 1e-6, (
        f"last-block trace must stay exact in the stack: rel-err {rel2:.3e}, "
        f"cosine {cos2:.9f}"
    )
    # sanity floor only: the end-to-end trace is still a descent direction.
    # Its size IS the F7 trade-off - the two numbers above are the result.
    assert math.isfinite(rel1) and cos1 > 0.0, (
        f"end-to-end trace lost the direction: rel-err {rel1:.3e}, cosine {cos1:.9f}"
    )
