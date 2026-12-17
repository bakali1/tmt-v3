"""Assembly gate (W-C8): the shared RoPE convention + the assembled read path.

CPU-only and fast. torch is not a repo dependency: these tests run when torch
is importable (or ``$TMT_TORCH_SITE`` points at an offline torch site-packages)
and skip otherwise.

Covered:
- the frozen RoPE convention: interleaved pairs, FP32 tables, a 2D rotation
  per pair (norms and q.k products preserved), frozen dataclass;
- both real blocks build their tables from the one shared implementation,
  bit-for-bit (no second local RoPE can drift in silently);
- the assembled stack (front-end -> delta -> window -> head) at reference
  scale with the max prepend budget (k=4 x 64 tok): a canary at the START of
  the first prepended slot measurably influences the first query position,
  and the id prefix is preserved exactly (no silent context truncation);
- the whole-slot drop rule: overflow by one slot drops the LOWEST-ranked slot
  whole - no slot is ever cut mid-way.
"""

from __future__ import annotations

import dataclasses

import pytest

from tmt3.core import rope
from tmt3.core.delta_block import DeltaBlock
from tmt3.core.frontend import FrontEnd
from tmt3.core.window_attn import WindowAttention
from tmt3.store.read_path import pack_context
from tmt3.store.slot_store import RetrievedSlot

torch = rope.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)

#: Reference single-block shape (unified plan §4.1).
D_MODEL, N_HEADS, WINDOW, CHUNK = 640, 8, 512, 64


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class FakeStore:
    """Deterministic stand-in exposing the frozen store interfaces."""

    def __init__(self, slots):
        # slots: iterable of (slot_id, text, vector)
        self._slots = [
            (int(sid), str(text), [float(v) for v in vec]) for sid, text, vec in slots
        ]

    def query(self, key_vector, k=4, include_non_retrievable=False):
        q = [float(v) for v in key_vector]
        scored = []
        for sid, text, vec in self._slots:
            score = float(sum(a * b for a, b in zip(q, vec)))
            scored.append((sid, text, score))
        scored.sort(key=lambda t: (-t[2], t[0]))
        return [
            RetrievedSlot(
                slot_id=sid, payload_raw_text=text, score=score,
                trust_tier="T1", role="user",
            )
            for sid, text, score in scored[:k]
        ]

    def iter_payloads(self, retrievable_only=True):
        for sid, text, _ in self._slots:
            yield sid, text

    def __len__(self):
        return len(self._slots)


def _slot_text(slot_id: int, n_words: int = 64) -> str:
    """A slot of exactly ``n_words`` core tokens by the conservative proxy.

    Every word is three alphanumeric characters -> ``ceil(3/4) == 1`` token.
    """
    return " ".join(f"{slot_id}{i:02d}" for i in range(n_words))


# ---------------------------------------------------------------------------
# the frozen RoPE convention
# ---------------------------------------------------------------------------
def test_rope_convention_is_frozen():
    r = rope.RoPE(8)
    assert r.half_dim == 4
    assert r.base == rope.DEFAULT_ROPE_BASE == 10000.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.base = 2.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.head_dim = 4
    with pytest.raises(ValueError):
        rope.RoPE(7)  # odd head_dim cannot be interleaved pairs
    with pytest.raises(ValueError):
        rope.RoPE(8, base=0.0)


@requires_torch
def test_rope_tables_are_fp32_and_position_stable():
    cos, sin = rope.rope_tables(17, 5)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert tuple(cos.shape) == (17, 5) and tuple(sin.shape) == (17, 5)
    cos2, sin2 = rope.rope_tables(17, 5)
    assert torch.equal(cos, cos2) and torch.equal(sin, sin2)
    # positions are rows: growing the table never changes an existing row
    cos_long, sin_long = rope.rope_tables(40, 5)
    assert torch.equal(cos_long[:17], cos) and torch.equal(sin_long[:17], sin)


@requires_torch
def test_rope_is_a_2d_rotation_per_interleaved_pair():
    x = torch.randn(2, 3, 5, 8)
    cos, sin = rope.rope_tables(5, 4)
    out = rope.apply_rope(x, cos, sin)

    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    c, s = cos[None, None], sin[None, None]
    expected = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)
    assert torch.equal(out, expected)

    # a rotation: norms and pairwise q.k products are preserved
    q, k = torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    qr, kr = rope.apply_rope(q, cos, sin), rope.apply_rope(k, cos, sin)
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose((qr * kr).sum(-1), (q * k).sum(-1), atol=1e-5)


@requires_torch
def test_rope_arithmetic_is_fp32_under_half_inputs():
    x = torch.randn(1, 2, 3, 8, dtype=torch.float16)
    cos, sin = rope.rope_tables(3, 4)
    out = rope.apply_rope(x, cos, sin)
    assert out.dtype == torch.float16
    assert torch.allclose(out.float(), rope.apply_rope(x.float(), cos, sin), atol=1e-3)


@requires_torch
def test_shared_rope_convention():
    """Both real blocks use the shared table bit-for-bit."""
    delta = DeltaBlock(d_model=D_MODEL, n_heads=N_HEADS, chunk=CHUNK, use_rope=True)
    window = WindowAttention(d_model=D_MODEL, n_heads=N_HEADS, window=WINDOW)
    assert delta.head_dim == window.d_head == D_MODEL // N_HEADS

    n_pos = 37
    ref_cos, ref_sin = rope.rope_tables(n_pos, D_MODEL // N_HEADS // 2)
    for block in (delta, window):
        cos, sin = block._rope_tables(n_pos)
        assert cos.dtype == torch.float32 and sin.dtype == torch.float32
        assert torch.equal(cos, ref_cos)
        assert torch.equal(sin, ref_sin)

    # the two blocks agree with each other exactly, and a grown window cache
    # still returns the same rows (the cache is an optimisation, not a table)
    assert torch.equal(delta._rope_tables(n_pos)[0], window._rope_tables(n_pos)[0])
    window._rope_tables(200)
    assert torch.equal(window._rope_tables(n_pos)[0], ref_cos)


@requires_torch
def test_delta_rope_state_carry_matches_full_sequence():
    block = DeltaBlock(d_model=64, n_heads=2, chunk=8, use_rope=True)
    torch.manual_seed(0)
    x = torch.randn(2, 40, 64)

    out_full, state_full = block.chunkwise(x)
    out_a, state_a = block.chunkwise(x[:, :16])
    out_b, state_b = block.chunkwise(x[:, 16:], state_a)

    # the position offset rides in the state, so the second call rotates at
    # positions 16..39 exactly like the full pass
    assert state_a.pos == 16 and state_b.pos == state_full.pos == 40
    assert torch.allclose(torch.cat((out_a, out_b), dim=1), out_full, atol=1e-4)
    assert torch.allclose(state_b.s, state_full.s, atol=1e-4)


# ---------------------------------------------------------------------------
# the assembled read path: no silent context truncation
# ---------------------------------------------------------------------------
@requires_torch
def test_no_silent_context_truncation():
    torch.manual_seed(0)
    frontend = FrontEnd("byte", D_MODEL)
    delta = DeltaBlock(d_model=D_MODEL, n_heads=N_HEADS, chunk=CHUNK, use_rope=True)
    window = WindowAttention(d_model=D_MODEL, n_heads=N_HEADS, window=WINDOW)

    store = FakeStore(
        [(sid, _slot_text(sid), [1.0, float(sid)]) for sid in range(1, 6)]
    )
    query = "q0 q1 q2 q3"
    packed = pack_context(store, query, [1.0, 0.0], arm="dense", k=4)
    # the max prepend budget: k=4 whole slots of 64 tokens, nothing dropped
    assert packed.slots == [1, 2, 3, 4]
    assert packed.n_tokens == 256 == 4 * 64

    prefix_text = packed.text[: len(packed.text) - len(query) - 1]
    ids = frontend.encode(packed.text)
    prefix_ids = frontend.encode(prefix_text)
    # the id prefix is preserved exactly - the front-end does not truncate it
    assert ids[: len(prefix_ids)] == prefix_ids
    assert prefix_ids == list(prefix_text.encode("utf-8"))
    # the canary is the first token of the first (top-ranked) prepended slot
    assert ids[0] == frontend.encode(_slot_text(1))[0]
    qpos = len(prefix_ids) + 1  # first query position

    def logits(token_ids):
        with torch.no_grad():
            x = frontend.embed(torch.tensor([token_ids], dtype=torch.long))
            x, _ = delta.chunkwise(x)
            x, _ = window.forward(x)
            return frontend.logits(x)

    base = logits(ids)
    canary_ids = list(ids)
    canary_ids[0] = frontend.encode("Z")[0]
    assert canary_ids[0] != ids[0]
    changed = logits(canary_ids)

    diff = (base[0, qpos] - changed[0, qpos]).abs().max().item()
    scale = base[0, qpos].abs().max().item()
    # measurably influenced, not an ulp: > 0.1% of the logit scale
    assert diff > 1e-3 * max(scale, 1.0)
    assert not torch.allclose(base[0, qpos], changed[0, qpos], rtol=1e-6, atol=0.0)


# ---------------------------------------------------------------------------
# the whole-slot drop rule
# ---------------------------------------------------------------------------
def test_whole_slot_drop_rule():
    store = FakeStore(
        [(sid, _slot_text(sid), [1.0, float(sid)]) for sid in range(1, 6)]
    )
    packed = pack_context(store, "query", [1.0, 0.0], arm="dense", k=5)
    # 5 slots of 64 tokens against the 256-token budget: exactly one too many
    assert packed.ranks["dense"] == {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    assert packed.slots == [1, 2, 3, 4]
    assert packed.n_tokens == 256
    for sid in (1, 2, 3, 4):
        assert _slot_text(sid) in packed.text  # kept whole
    assert _slot_text(5) not in packed.text  # lowest-ranked dropped whole
