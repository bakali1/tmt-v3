"""Hypothesis property-based fuzz tests for MoE, CL data, and CE ruler.

CPU-only, tiny shapes, fast deterministic sweeps (`max_examples=30, deadline=None`).
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

torch = pytest.importorskip("torch")

from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import lora as lora_mod  # noqa: E402
from tmt3.eval import ce_ruler  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.moe import package as moe_package  # noqa: E402
from tmt3.moe import router as moe_router  # noqa: E402


def _make_fake_corpus(root: Path, seed: int) -> cl_data.Phase4aCorpus:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("t1.txt", "t2.txt", "t3.txt"):
        docs = [
            f"{name} doc {i} " + "".join(chr(ord("a") + int(c)) for c in rng.integers(0, 26, 24))
            for i in range(10)
        ]
        (root / name).write_bytes("\n\n".join(docs).encode("utf-8"))
    for name in ("fw_replay.txt", "fw_retain_eval.txt"):
        docs = [
            f"{name} unique {i} " + "".join(chr(ord("a") + int(c)) for c in rng.integers(0, 26, 24))
            for i in range(4)
        ]
        (root / name).write_bytes("\n\n".join(docs).encode("utf-8"))
    synth_train = "\n".join(
        f"card|tr{i}|T1|train fact {i} payload {int(rng.integers(0, 100000))}"
        for i in range(4)
    )
    (root / "synth_train.txt").write_text(synth_train + "\n", encoding="utf-8")
    synth_eval = "\n".join(
        [
            "card|ev0|T1|heldout eval fact alpha zeta 999888",
            "query|q0|ev0|exact_span|What is the heldout eval fact?|alpha zeta 999888",
        ]
    )
    (root / "synth_fact_eval.txt").write_text(synth_eval + "\n", encoding="utf-8")
    return cl_data.load_corpus(root, verify_disjoint=True)


# ---------------------------------------------------------------------------
# moe/router.py
# ---------------------------------------------------------------------------
@settings(max_examples=30, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=6),
    n_experts=st.integers(min_value=1, max_value=6),
    logits_scale=st.sampled_from([0.0, 1.0, 50.0, 500.0]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_router_topk_and_aux_invariants(batch, n_experts, logits_scale, seed):
    gen = torch.Generator().manual_seed(seed)
    k = 1 if n_experts == 1 else (seed % n_experts) + 1
    logits = torch.randn((batch, n_experts), generator=gen, dtype=torch.float32) * logits_scale
    probs = torch.softmax(logits, dim=-1)

    idx, weights = moe_router.topk_deterministic(probs, k)
    assert idx.shape == (batch, k)
    assert weights.shape == (batch, k)
    assert torch.isfinite(weights).all()
    assert bool((idx >= 0).all()) and bool((idx < n_experts).all())
    # Ascending canonical order => strictly increasing => unique expert IDs per row.
    if k > 1:
        assert bool((idx[:, 1:] > idx[:, :-1]).all())
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch), atol=1e-5, rtol=1e-5)

    # Exact ties always pick [0, 1, ..., k-1].
    tied = torch.full((batch, n_experts), 1.0 / n_experts, dtype=torch.float32)
    t_idx, t_w = moe_router.topk_deterministic(tied, k)
    expected = torch.arange(k, dtype=torch.long).unsqueeze(0).expand(batch, k)
    assert torch.equal(t_idx, expected)
    assert torch.allclose(t_w.sum(dim=-1), torch.ones(batch), atol=1e-5)

    aux = moe_router.switch_aux_loss(probs, idx, alpha=0.01)
    assert aux is not None and torch.isfinite(aux) and float(aux.item()) >= 0.0
    assert moe_router.switch_aux_loss(probs, idx, alpha=0.0) is None


@settings(max_examples=30, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=5),
    n_experts=st.integers(min_value=1, max_value=5),
    d_model=st.sampled_from([4, 8, 16]),
    mode=st.sampled_from(["learned", "oracle", "cosine"]),
    use_cap=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_moe_router_route_invariants(batch, n_experts, d_model, mode, use_cap, seed):
    torch.manual_seed(seed)
    k = 1 if n_experts == 1 else min(2, n_experts)
    cfg = moe_router.RouterConfig(
        n_experts=n_experts,
        top_k=k,
        mode=mode,
        aux_alpha=0.01,
        capacity_factor=1.25 if use_cap else None,
    )
    router = moe_router.MoERouter(d_model, cfg)
    pooled = torch.randn((batch, d_model), dtype=torch.float32)
    labels = None
    if mode == "oracle":
        labels = torch.randint(-1, n_experts, (batch,), dtype=torch.long)
    out = router.route(pooled, labels=labels, step=seed % 5)

    assert out.probs.shape == (batch, n_experts)
    assert torch.isfinite(out.probs).all()
    assert torch.allclose(out.probs.sum(dim=-1), torch.ones(batch), atol=1e-5)
    assert out.top_idx.shape == (batch, k)
    assert out.top_weights.shape == (batch, k)
    assert torch.isfinite(out.top_weights).all()
    assert bool((out.dropped_fraction >= 0.0).item()) and bool((out.dropped_fraction <= 1.0).item())
    if not use_cap:
        assert float(out.dropped_fraction.item()) == 0.0
    if out.aux_loss is not None:
        assert torch.isfinite(out.aux_loss) and float(out.aux_loss.item()) >= 0.0


# ---------------------------------------------------------------------------
# moe/experts.py
# ---------------------------------------------------------------------------
@settings(max_examples=30, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=8),
    n_experts=st.integers(min_value=1, max_value=4),
    rank=st.integers(min_value=1, max_value=4),
    scale=st.floats(min_value=0.1, max_value=4.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_gathered_delta_invariants(batch, seq_len, n_experts, rank, scale, seed):
    d_in, d_out = 8, 6
    gen = torch.Generator().manual_seed(seed)
    k = 1 if n_experts == 1 else min(2, n_experts)
    x = torch.randn((batch, seq_len, d_in), generator=gen, requires_grad=True)
    a = (torch.randn((n_experts, rank, d_in), generator=gen) * 0.1).requires_grad_()
    b = (torch.randn((n_experts, d_out, rank), generator=gen) * 0.1).requires_grad_()
    top_idx = torch.randint(0, n_experts, (batch, k), generator=gen)
    raw_w = torch.rand((batch, k), generator=gen) + 1e-3
    top_weights = raw_w / raw_w.sum(dim=-1, keepdim=True)

    y = moe_experts.gathered_delta(x, a, b, top_idx, top_weights, scale)
    assert y.shape == (batch, seq_len, d_out)
    assert torch.isfinite(y).all()

    # Zero input => exact zero output.
    y_zero = moe_experts.gathered_delta(torch.zeros_like(x), a, b, top_idx, top_weights, scale)
    assert float(y_zero.abs().max().item()) == 0.0

    # Linearity in scale.
    y_double = moe_experts.gathered_delta(x.detach(), a.detach(), b.detach(), top_idx, top_weights, 2.0 * scale)
    assert torch.allclose(y_double, 2.0 * y.detach(), atol=1e-5, rtol=1e-5)

    # Gradient finiteness.
    y.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()


@settings(max_examples=30, deadline=None)
@given(
    ranks=st.lists(st.integers(min_value=1, max_value=6), min_size=1, max_size=4),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_mixed_rank_block_param_counts_and_zero_input(ranks, seed):
    d_model, d_ff = 16, 32
    n_experts = len(ranks)
    alphas = tuple(2.0 * r for r in ranks)
    block = moe_experts._MixedRankBlockExperts(
        d_model, d_ff, n_experts, ranks, alphas, lora_mod.LORA_TARGETS, seed=seed
    )
    counts = block.per_expert_param_counts()
    assert len(counts) == n_experts
    assert sum(counts) == sum(p.numel() for p in block.parameters())
    assert all(c > 0 for c in counts)

    top_idx = torch.tensor([[i] for i in range(n_experts)], dtype=torch.long)
    top_weights = torch.ones((n_experts, 1), dtype=torch.float32)
    x_zero = torch.zeros((n_experts, 3, d_model), dtype=torch.float32)
    out = block.delta_for_target(x_zero, lora_mod.LORA_TARGETS[0], top_idx, top_weights)
    assert out.shape == (n_experts, 3, d_model)
    assert torch.isfinite(out).all()
    assert float(out.abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# moe/package.py
# ---------------------------------------------------------------------------
@settings(max_examples=30, deadline=None)
@given(
    keys=st.lists(
        st.text(alphabet="abcde_0123", min_size=1, max_size=8),
        min_size=1,
        max_size=5,
        unique=True,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_package_digest_order_independence_and_meta(keys, seed):
    rng = np.random.default_rng(seed)
    state = {k: rng.standard_normal((2, 3)).astype(np.float32) for k in keys}
    d1 = moe_package.weights_sha256(state)
    reversed_state = {k: state[k] for k in reversed(keys)}
    d2 = moe_package.weights_sha256(reversed_state)
    assert d1 == d2 and len(d1) == 64

    # Perturbing one float changes the digest.
    first = keys[0]
    perturbed = dict(state)
    arr = state[first].copy()
    arr[0, 0] += np.float32(1.0)
    perturbed[first] = arr
    assert moe_package.weights_sha256(perturbed) != d1

    # ExpertPackageMeta roundtrip.
    meta = moe_package.ExpertPackageMeta(
        expert_id=seed % 8,
        parent_expert=None,
        spawn_trigger="fuzz",
        trust_tier="T0",
        task_history=("T1",),
        weights_sha256=d1,
    )
    assert moe_package.ExpertPackageMeta.from_dict(meta.to_dict()) == meta

    with pytest.raises(moe_package.PackageError):
        moe_package.ExpertPackageMeta(
            expert_id=-1,
            parent_expert=None,
            spawn_trigger=None,
            trust_tier="T0",
            task_history=(),
            weights_sha256=d1,
        )
    with pytest.raises(moe_package.PackageError):
        moe_package.ExpertPackageMeta(
            expert_id=0,
            parent_expert=None,
            spawn_trigger=None,
            trust_tier="BAD_TIER",
            task_history=(),
            weights_sha256=d1,
        )
    with pytest.raises(moe_package.PackageError):
        moe_package.ExpertPackageMeta(
            expert_id=0,
            parent_expert=None,
            spawn_trigger=None,
            trust_tier="T0",
            task_history=(),
            weights_sha256="short",
        )


@settings(max_examples=30, deadline=None)
@given(
    n_experts=st.integers(min_value=-1, max_value=10),
    replay_slot=st.one_of(st.none(), st.integers(min_value=-1, max_value=9)),
    resumable=st.booleans(),
)
def test_fuzz_k8_package_contract(n_experts, replay_slot, resumable):
    valid = (
        5 <= n_experts <= 8
        and replay_slot is not None
        and 0 <= replay_slot < n_experts
        and not resumable
    )
    if valid:
        out = moe_package.k8_package_contract(
            n_experts=n_experts,
            reserved_replay_slot=replay_slot,
            resumable=resumable,
        )
        assert out["n_experts"] == n_experts
        assert out["reserved_replay_slot"] == replay_slot
        assert out["resumable"] is False
    else:
        with pytest.raises(moe_package.PackageError):
            moe_package.k8_package_contract(
                n_experts=n_experts,
                reserved_replay_slot=replay_slot,
                resumable=resumable,
            )


# ---------------------------------------------------------------------------
# cl/data.py & OrderFreeJointStream
# ---------------------------------------------------------------------------
@settings(max_examples=30, deadline=None)
@given(
    n_docs=st.integers(min_value=2, max_value=12),
    train_frac=st.floats(min_value=0.1, max_value=0.95, allow_nan=False, allow_infinity=False),
    window_len=st.integers(min_value=1, max_value=32),
    start=st.integers(min_value=0, max_value=50),
)
def test_fuzz_cl_data_split_and_window(n_docs, train_frac, window_len, start):
    docs = [f"document_{i}".encode("utf-8") for i in range(n_docs)]
    raw = cl_data.join_documents(docs)
    assert cl_data.parse_documents(raw) == docs

    train, ev = cl_data.split_documents(raw, train_fraction=train_frac)
    assert len(train) >= 1 and len(ev) >= 1
    assert train + ev == docs
    assert set(train).isdisjoint(set(ev))

    win = cl_data.read_window(raw, start, window_len)
    assert len(win) == window_len


@settings(max_examples=30, deadline=None)
@given(
    steps_per_task=st.integers(min_value=0, max_value=3),
    batch_size=st.integers(min_value=1, max_value=2),
    grad_accum=st.integers(min_value=1, max_value=2),
    seq_len=st.integers(min_value=4, max_value=12),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fuzz_order_free_joint_stream_invariants(
    steps_per_task, batch_size, grad_accum, seq_len, seed
):
    with tempfile.TemporaryDirectory() as tmp:
        corpus = _make_fake_corpus(Path(tmp), seed=seed)
        s1 = cl_data.OrderFreeJointStream(
            corpus,
            steps_per_task=steps_per_task,
            batch_size=batch_size,
            grad_accum=grad_accum,
            seq_len=seq_len,
            seed=seed,
        )
        s2 = cl_data.OrderFreeJointStream(
            corpus,
            steps_per_task=steps_per_task,
            batch_size=batch_size,
            grad_accum=grad_accum,
            seq_len=seq_len,
            seed=seed,
        )
        # Determinism & valid permutation coverage.
        assert np.array_equal(s1.perm, s2.perm)
        assert len(s1.perm) == s1.total_slots
        assert sorted(s1.perm.tolist()) == list(range(s1.total_slots))
        assert s1.source_counts() == s2.source_counts()
        assert sum(s1.source_counts().values()) == s1.total_slots
        assert sum(s1.stage_counts().values()) == s1.total_slots

        # Stage-level source counts match sequential StageStream plans exactly.
        for i, stage in enumerate(s1.stages):
            name = cl_data.TASK_NAMES[i]
            assert s1.stage_source_counts()[name] == stage.source_counts
            assert s1.stage_counts()[name] == s1.stage_slots

        for step in range(s1.total_steps):
            x, y = s1.batch_for_step(step)
            assert x.shape == (batch_size * grad_accum, seq_len)
            assert y.shape == (batch_size * grad_accum, seq_len)
            assert np.array_equal(x[:, 1:], y[:, :-1])


# ---------------------------------------------------------------------------
# eval/ce_ruler.py
# ---------------------------------------------------------------------------
@settings(max_examples=30, deadline=None)
@given(
    n_slices=st.integers(min_value=1, max_value=6),
    slice_bytes=st.integers(min_value=16, max_value=64),
    extra=st.integers(min_value=0, max_value=100),
)
def test_fuzz_ce_ruler_disjoint_slices(n_slices, slice_bytes, extra):
    need = ce_ruler.min_disjoint_bytes(n_slices, slice_bytes)
    raw = bytes(range(256)) * ((need + extra) // 256 + 1)
    raw = raw[: need + extra]
    spans = ce_ruler._split_slices_with_spans(
        raw, n_slices, slice_bytes, slice_mode=ce_ruler.SLICE_MODE_DISJOINT
    )
    assert len(spans) == n_slices
    for (s0, e0, d0), (s1, e1, d1) in zip(spans, spans[1:]):
        assert e0 - s0 == slice_bytes + 1 and len(d0) == slice_bytes + 1
        assert e1 - s1 == slice_bytes + 1 and len(d1) == slice_bytes + 1
        assert e0 <= s1  # strictly disjoint


@settings(max_examples=30, deadline=None)
@given(
    vals_a=st.lists(
        st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
    vals_b=st.lists(
        st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
)
def test_fuzz_ce_ruler_aggregate_invariants(vals_a, vals_b):
    nats1, se1, pd1, pd_se1 = ce_ruler._aggregate({"A": vals_a, "B": vals_b})
    nats2, se2, pd2, pd_se2 = ce_ruler._aggregate({"B": list(reversed(vals_b)), "A": list(reversed(vals_a))})
    assert math.isfinite(nats1) and nats1 >= 0.0
    assert math.isfinite(se1) and se1 >= 0.0
    assert math.isclose(nats1, nats2, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(se1, se2, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(pd1["A"], pd2["A"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(pd_se1["B"], pd_se2["B"], rel_tol=1e-12, abs_tol=1e-12)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_fuzz_ce_ruler_checkpoint_roundtrip_and_corruption(seed):
    rng = np.random.default_rng(seed)
    contexts = np.array([0, 1 << 56, 2 << 56], dtype=np.uint64)
    logits = rng.standard_normal((3, ce_ruler.VOCAB))
    logits -= logits.max(axis=1, keepdims=True)
    logprobs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ckpt.npz"
        digest = ce_ruler.write_checkpoint(path, contexts, logprobs)
        assert len(digest) == 64
        model = ce_ruler.load_checkpoint(path)
        out = model.logprobs(b"abcde")
        assert out.shape == (5, ce_ruler.VOCAB)
        assert np.isfinite(out).all()

        # Truncate file -> CheckpointError.
        raw = path.read_bytes()
        path.write_bytes(raw[:-5])
        with pytest.raises(ce_ruler.CheckpointError):
            ce_ruler.load_checkpoint(path)
