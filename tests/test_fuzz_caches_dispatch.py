"""Hypothesis property-based fuzz tests for T0 cache and packed mixed-rank dispatch.

CPU-only, tiny shapes, fast deterministic sweeps (`max_examples=30, deadline=None`).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

torch = pytest.importorskip("torch")

from tmt3.cl import lora as lora_mod  # noqa: E402
from tmt3.cl import t0_cache  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402


# ---------------------------------------------------------------------------
# cl/t0_cache.py (#44-#47)
# ---------------------------------------------------------------------------
@settings(max_examples=30, deadline=None)
@given(
    anchor=st.text(alphabet="abcdef0123456789", min_size=1, max_size=16),
    eval_max_bytes=st.integers(min_value=1, max_value=1_000_000),
    slice_mode=st.sampled_from(["disjoint", "legacy_overlap"]),
    prefix_len=st.integers(min_value=1, max_value=128),
    code_h=st.text(alphabet="abcdef0123456789", min_size=1, max_size=16),
    guard=st.text(alphabet="xyz012345", min_size=1, max_size=12),
    score=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_fuzz_t0_cache_key_sensitivity_and_corruption(
    anchor, eval_max_bytes, slice_mode, prefix_len, code_h, guard, score
):
    key = t0_cache.Key(anchor, eval_max_bytes, slice_mode, prefix_len, code_h)
    snapshot = {"point": {"score": score}}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "entry.json"
        # Missing file -> graceful None.
        assert t0_cache.read(path, key, guard) is None

        t0_cache.publish(path, key, guard, snapshot)
        # Hit returns equivalent snapshot.
        assert t0_cache.read(path, key, guard) == snapshot

        # Mutating any single key field or guard must miss.
        assert t0_cache.read(path, key._replace(anchor_hash=anchor + "_x"), guard) is None
        assert t0_cache.read(path, key._replace(eval_max_bytes=eval_max_bytes + 1), guard) is None
        other_mode = "legacy_overlap" if slice_mode == "disjoint" else "disjoint"
        assert t0_cache.read(path, key._replace(slice_mode=other_mode), guard) is None
        assert t0_cache.read(path, key._replace(prefix_len=prefix_len + 1), guard) is None
        assert t0_cache.read(path, key._replace(code_hash=code_h + "_x"), guard) is None
        assert t0_cache.read(path, key, guard + "_changed") is None

        # Publishing to an existing key must refuse to overwrite.
        with pytest.raises(FileExistsError):
            t0_cache.publish(path, key, guard, {"point": {"score": -1.0}})
        assert t0_cache.read(path, key, guard) == snapshot

        # Corrupted digest / truncated bytes -> graceful None.
        raw = path.read_bytes()
        path.write_bytes(raw[:-2])
        assert t0_cache.read(path, key, guard) is None
        corrupted = (b"0" if raw[:1] != b"0" else b"1") + raw[1:]
        path.write_bytes(corrupted)
        assert t0_cache.read(path, key, guard) is None


@settings(max_examples=30, deadline=None)
@given(
    content_a=st.text(alphabet="abcdefghij0123456789 \n", min_size=0, max_size=40),
    content_b=st.text(alphabet="abcdefghij0123456789 \n", min_size=0, max_size=40),
)
def test_fuzz_t0_cache_code_hash_sensitivity(content_a, content_b):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / "src/tmt3/dummy.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content_a, encoding="utf-8")
        ha = t0_cache.code_hash(root)
        target.write_text(content_b, encoding="utf-8")
        hb = t0_cache.code_hash(root)
        assert (ha == hb) == (content_a == content_b)


# ---------------------------------------------------------------------------
# Packed mixed-rank dispatch (#46)
# ---------------------------------------------------------------------------
def _naive_mixed_rank_delta(block, x, target: str, top_idx, top_weights):
    """Per-token, per-expert reference loop over ``_MixedRankBlockExperts``."""
    b, t, _ = x.shape
    k = int(top_idx.shape[1])
    out_dim = block.d_ff if target in ("gate", "up") else block.d_model
    out = torch.zeros((b, t, out_dim), dtype=x.dtype, device=x.device)
    for bi in range(b):
        for ki in range(k):
            expert = int(top_idx[bi, ki].item())
            w = top_weights[bi, ki]
            locs = block.logical_locations(expert)
            a_param, a_pos = locs[f"{target}_A"]
            b_param, b_pos = locs[f"{target}_B"]
            scale = block.logical_scale(expert)
            xa = x[bi] @ a_param[a_pos].T
            y = xa @ b_param[b_pos].T
            out[bi] = out[bi] + (w * scale) * y
    return out


@settings(max_examples=30, deadline=None)
@given(
    ranks=st.lists(st.sampled_from([16, 24, 32]), min_size=2, max_size=4),
    batch=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=5),
    target=st.sampled_from(lora_mod.LORA_TARGETS),
    zero_weights=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_packed_mixed_rank_dispatch_parity_and_grads(
    ranks, batch, seq_len, target, zero_weights, seed
):
    d_model, d_ff = 32, 64
    n_experts = len(ranks)
    alphas = tuple(2.0 * float(r) for r in ranks)
    block_opt = moe_experts._MixedRankBlockExperts(
        d_model, d_ff, n_experts, ranks, alphas, lora_mod.LORA_TARGETS, seed=seed
    )
    block_ref = moe_experts._MixedRankBlockExperts(
        d_model, d_ff, n_experts, ranks, alphas, lora_mod.LORA_TARGETS, seed=seed
    )
    assert block_opt._packed_dispatch is True

    gen = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        for (name, p_opt), (_, p_ref) in zip(
            block_opt.named_parameters(), block_ref.named_parameters()
        ):
            if "_B" in name:
                p_opt.copy_(torch.randn(p_opt.shape, generator=gen) * 0.05)
            p_ref.copy_(p_opt)

    # Deliberately unsorted / potentially repeated / single-expert assignments.
    top_idx = torch.randint(0, n_experts, (batch, 1), generator=gen, dtype=torch.long)
    if zero_weights:
        top_weights = torch.zeros((batch, 1), dtype=torch.float32)
    else:
        top_weights = torch.rand((batch, 1), generator=gen, dtype=torch.float32) + 0.05

    in_dim = d_ff if target == "down" else d_model
    x_opt = torch.randn((batch, seq_len, in_dim), generator=gen, requires_grad=True)
    x_ref = x_opt.detach().clone().requires_grad_()

    block_opt.zero_grad(set_to_none=True)
    block_ref.zero_grad(set_to_none=True)

    y_opt = block_opt.delta_for_target(x_opt, target, top_idx, top_weights)
    y_ref = block_ref._delta_for_target_grouped(x_ref, target, top_idx, top_weights)
    y_naive = _naive_mixed_rank_delta(block_ref, x_ref.detach(), target, top_idx, top_weights)

    assert torch.allclose(y_opt, y_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(y_opt, y_naive, atol=1e-5, rtol=1e-5)
    if zero_weights:
        assert float(y_opt.abs().max().item()) == 0.0

    y_opt.square().sum().backward()
    y_ref.square().sum().backward()
    assert x_opt.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    ref_params = dict(block_ref.named_parameters())
    for name, p_opt in block_opt.named_parameters():
        p_ref = ref_params[name]
        assert (p_opt.grad is None) == (p_ref.grad is None)
        if p_opt.grad is not None:
            assert torch.allclose(p_opt.grad, p_ref.grad, atol=1e-6, rtol=1e-6)


@settings(max_examples=30, deadline=None)
@given(
    ranks=st.lists(st.sampled_from([2, 4, 8, 16]), min_size=2, max_size=4),
    top_k=st.sampled_from([1, 2]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_small_rank_grouped_dispatch_matches_naive(ranks, top_k, seed):
    d_model, d_ff = 16, 32
    n_experts = len(ranks)
    k = min(top_k, n_experts)
    alphas = tuple(2.0 * float(r) for r in ranks)
    block = moe_experts._MixedRankBlockExperts(
        d_model, d_ff, n_experts, ranks, alphas, (lora_mod.LORA_TARGETS[0],), seed=seed
    )
    gen = torch.Generator().manual_seed(seed + 31)
    with torch.no_grad():
        for name, param in block.named_parameters():
            if "_B" in name:
                param.copy_(torch.randn(param.shape, generator=gen) * 0.05)

    x = torch.randn((2, 3, d_model), generator=gen, dtype=torch.float32)
    top_idx = torch.randint(0, n_experts, (2, k), generator=gen, dtype=torch.long)
    top_weights = torch.rand((2, k), generator=gen, dtype=torch.float32)
    out = block.delta_for_target(x, lora_mod.LORA_TARGETS[0], top_idx, top_weights)
    naive = _naive_mixed_rank_delta(block, x, lora_mod.LORA_TARGETS[0], top_idx, top_weights)
    assert torch.allclose(out, naive, atol=1e-5, rtol=1e-5)
