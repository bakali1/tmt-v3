"""Tests for Lane T1-C: remove per-step syncs and per-doc .item() loops."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import run_phase4_cl as phase4a  # noqa: E402
from tmt3.moe.experts import ExpertConfig, ExpertStack  # noqa: E402
from tmt3.moe.router import MoERouter, RouterConfig  # noqa: E402


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


class _DummyFrontend(nn.Module):
    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, d)


class _DummyMLP(nn.Module):
    def __init__(self, d: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        self.gate = nn.Linear(d, d_ff, bias=False)


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int = 6, d: int = 64, d_ff: int = 128) -> None:
        super().__init__()
        self.frontend = _DummyFrontend(d)
        self.mlps = nn.ModuleList([_DummyMLP(d, d_ff) for _ in range(n_layers)])
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(n_layers)])


def _reference_proto_assign(
    router: MoERouter,
    keys: torch.Tensor,
    *,
    update: bool = True,
    stage=None,
    step=None,
    source=None,
) -> torch.Tensor:
    """Exact pre-T1-C reference implementation of MoERouter.proto_assign."""
    with torch.no_grad():
        keys = router._normalize(keys.detach())
        thresh = float(router.config.sim_threshold)
        beta = float(router.config.ema_beta)
        margin = float(router.config.probation_margin)
        block = max(1, int(router.config.claim_block))
        mode = str(router.config.claim_block_mode)
        out: list[int] = []

        def doc_source(index: int):
            if source is None:
                return None
            if isinstance(source, (list, tuple)):
                return str(source[index]) if index < len(source) else None
            return str(source)

        rslot = (
            int(router.config.reserve_replay_slot)
            if router.config.reserve_replay_slot is not None
            else None
        )
        replay_src_set = {str(s) for s in router.config.replay_sources}
        task_mask = router.active_mask
        if rslot is not None and update:
            task_mask = router.active_mask.clone()
            task_mask[rslot] = False

        for b in range(int(keys.shape[0])):
            x = keys[b]
            src = doc_source(b)
            if (
                rslot is not None
                and update
                and src is not None
                and src in replay_src_set
                and bool(router.active_mask[rslot].item())
            ):
                out.append(rslot)
                if not bool(router.proto_filled[rslot].item()):
                    router._claim_slot(rslot, x, stage=stage, step=step, source=src)
                else:
                    router._update_slot(rslot, x, beta)
                continue
            sims = router.proto_centroids @ x
            avail = router.proto_filled & (task_mask if update else router.active_mask)
            neg_inf = torch.finfo(sims.dtype).min
            free_mask = (task_mask if update else router.active_mask) & ~router.proto_filled
            free_idx = free_mask.nonzero()
            free = int(free_idx[0].item()) if int(free_idx.numel()) else None
            prob_sims = sims.masked_fill(~(avail & (router.proto_probation > 0)), neg_inf)
            if bool((router.proto_probation > 0).any()) and float(prob_sims.max()) >= margin:
                slot = int(torch.argmax(prob_sims).item())
                out.append(slot)
                if update:
                    router._update_slot(slot, x, beta)
                    router.proto_probation[slot] = torch.clamp_min(
                        router.proto_probation[slot] - 1, 0
                    )
                continue
            if not bool(avail.any()):
                if free is not None:
                    slot = free
                else:
                    alt = task_mask.nonzero()
                    if int(alt.numel()) == 0:
                        if rslot is not None and update:
                            raise ValueError(
                                f"no active non-reserved slot available "
                                f"(reserve_replay_slot={rslot})"
                            )
                        slot = 0
                    else:
                        slot = int(alt[0].item())
                out.append(slot)
                if update and free is not None:
                    router._claim_slot(free, x, stage=stage, step=step, source=src)
                continue
            best = sims.masked_fill(~avail, neg_inf)
            best_slot = int(torch.argmax(best).item())
            if not update:
                out.append(best_slot)
                continue
            best_sim = float(best.max().item())
            below = bool(best_sim < thresh)
            if free is not None and block > 1 and mode == "mean":
                router._proto_recent.append(x.detach().clone())
                if len(router._proto_recent) > block:
                    router._proto_recent.pop(0)
                if len(router._proto_recent) == block:
                    block_mean = torch.stack(router._proto_recent, dim=0).mean(dim=0)
                    block_mean = torch.nn.functional.normalize(block_mean, dim=-1)
                    block_sims = router.proto_centroids @ block_mean
                    best_block = block_sims.masked_fill(~avail, neg_inf)
                    if float(best_block.max().item()) < thresh:
                        router._claim_slot(
                            free,
                            block_mean.detach(),
                            block_size=block,
                            stage=stage,
                            step=step,
                            source=src,
                        )
                        router._proto_recent.clear()
                        out.append(free)
                        continue
                router._update_slot(best_slot, x, beta)
                out.append(best_slot)
                continue
            if free is not None and below:
                if block <= 1:
                    out.append(free)
                    router._claim_slot(free, x, stage=stage, step=step, source=src)
                    continue
                router._proto_pending.append(x.detach().clone())
                if len(router._proto_pending) > block:
                    router._proto_pending.pop(0)
                router._proto_streak += 1
                if router._proto_streak >= block:
                    seed = torch.stack(router._proto_pending[-block:], dim=0).mean(dim=0)
                    seed = torch.nn.functional.normalize(seed, dim=-1)
                    router._claim_slot(
                        free, seed.detach(), block_size=block, stage=stage, step=step, source=src
                    )
                    router._proto_streak = 0
                    router._proto_pending.clear()
                    out.append(free)
                    continue
                router._update_slot(best_slot, x, beta)
                out.append(best_slot)
                continue
            if not below:
                router._proto_streak = 0
                router._proto_pending.clear()
                router._proto_recent.clear()
            out.append(best_slot)
            router._update_slot(best_slot, x, beta)
    return torch.tensor(out, dtype=torch.long, device=keys.device).reshape(-1, 1)


# ---------------------------------------------------------------------------
# 1. _grads_finite (L-inf norm, 1 host sync per device)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "value,expected",
    [
        (1e30, True),
        (-1e30, True),
        (float("inf"), False),
        (float("-inf"), False),
        (float("nan"), False),
    ],
)
def test_grads_finite_values(device: torch.device, value: float, expected: bool) -> None:
    p1 = nn.Parameter(torch.zeros(4, 4, device=device, dtype=torch.float32))
    p2 = nn.Parameter(torch.zeros(4, 4, device=device, dtype=torch.float32))
    p1.grad = torch.ones_like(p1)
    p2.grad = torch.full_like(p2, value)
    assert phase4a._grads_finite([p1, p2]) is expected


@pytest.mark.parametrize("device", _devices())
def test_grads_finite_edge_cases(device: torch.device) -> None:
    # Empty params & all-None grads
    assert phase4a._grads_finite([]) is True
    p_none = nn.Parameter(torch.zeros(4, device=device))
    p_empty = nn.Parameter(torch.zeros(0, device=device))
    p_empty.grad = torch.zeros(0, device=device)
    assert phase4a._grads_finite([p_none, p_empty]) is True

    # Mixed dtypes on same device (finite + non-finite)
    pf32 = nn.Parameter(torch.zeros(8, device=device, dtype=torch.float32))
    pf16 = nn.Parameter(torch.zeros(8, device=device, dtype=torch.float16))
    pf32.grad = torch.full_like(pf32, 1e30)
    pf16.grad = torch.full_like(pf16, 100.0)
    assert phase4a._grads_finite([pf32, pf16]) is True
    pf16.grad[3] = float("nan")
    assert phase4a._grads_finite([pf32, pf16]) is False

    # Sparse grad
    ps = SimpleNamespace(
        grad=torch.sparse_coo_tensor(
            indices=torch.tensor([[0, 2]], device=device),
            values=torch.tensor([1.0, float("inf")], device=device),
            size=(4,),
        )
    )
    assert phase4a._grads_finite([ps]) is False
    ps_ok = SimpleNamespace(
        grad=torch.sparse_coo_tensor(
            indices=torch.tensor([[0, 2]], device=device),
            values=torch.tensor([1.0, 1e30], device=device),
            size=(4,),
        )
    )
    assert phase4a._grads_finite([ps_ok]) is True


@pytest.mark.parametrize("device", _devices())
def test_grads_finite_single_sync_per_device(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = [nn.Parameter(torch.zeros(4, 4, device=device)) for _ in range(16)]
    for p in params:
        p.grad = torch.randn_like(p)

    item_calls = 0
    orig_item = torch.Tensor.item

    def counting_item(self):
        nonlocal item_calls
        item_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    assert phase4a._grads_finite(params) is True
    assert item_calls == 1


def test_grads_finite_fallback_without_foreach_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(torch, "_foreach_norm", raising=True)
    p1 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p2 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
    p1.grad = torch.full_like(p1, 1e30)
    p2.grad = torch.full_like(p2, -1e30)
    assert phase4a._grads_finite([p1, p2]) is True
    p2.grad[0] = float("nan")
    assert phase4a._grads_finite([p1, p2]) is False


# ---------------------------------------------------------------------------
# 2. proto_assign parity, _last_proto_slots, data_ptr invariance, sync count
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "cfg_kwargs,seed_first",
    [
        (
            dict(
                n_experts=8,
                mode="proto",
                sim_threshold=0.20,
                ema_beta=0.1,
                reserve_replay_slot=1,
                replay_sources=("replay",),
                claim_block=1,
                claim_block_mode="consecutive",
                probation_docs=0,
            ),
            False,
        ),
        (
            dict(
                n_experts=4,
                mode="proto",
                sim_threshold=0.20,
                ema_beta=0.2,
                reserve_replay_slot=None,
                replay_sources=("replay",),
                claim_block=4,
                claim_block_mode="consecutive",
                probation_docs=0,
            ),
            False,
        ),
        (
            dict(
                n_experts=4,
                mode="proto",
                sim_threshold=0.20,
                ema_beta=0.2,
                reserve_replay_slot=1,
                replay_sources=("replay",),
                claim_block=4,
                claim_block_mode="mean",
                probation_docs=0,
            ),
            False,
        ),
        (
            dict(
                n_experts=4,
                mode="proto",
                sim_threshold=0.20,
                ema_beta=0.1,
                reserve_replay_slot=None,
                replay_sources=("replay",),
                claim_block=1,
                claim_block_mode="consecutive",
                probation_docs=3,
                probation_margin=0.25,
            ),
            True,
        ),
    ],
)
def test_proto_assign_parity_and_ptrs(
    device: torch.device, cfg_kwargs: dict, seed_first: bool
) -> None:
    d = 64
    rc = RouterConfig(**cfg_kwargs)
    r_new = MoERouter(d, rc).to(device)
    r_ref = MoERouter(d, rc).to(device)

    ptrs_before = {
        name: int(buf.data_ptr())
        for name, buf in r_new.named_buffers()
        if name.startswith("proto_")
    }

    torch.manual_seed(2026)
    if seed_first:
        seed = torch.randn(d, device=device)
        r_new.seed_centroid(0, seed, stage="s0", step=0, source="seed")
        r_ref.seed_centroid(0, seed.clone(), stage="s0", step=0, source="seed")

    srcs = ["t0", "t1", "replay", "t2", "t0", "replay", "t3", "t1", "t0", "t2"]
    for step in range(8):
        keys = torch.randn(len(srcs), d, device=device)
        idx_new = r_new.proto_assign(
            keys, update=True, stage=f"s{step // 4}", step=step, source=srcs
        )
        idx_ref = _reference_proto_assign(
            r_ref, keys, update=True, stage=f"s{step // 4}", step=step, source=srcs
        )
        assert idx_new.device == keys.device
        assert idx_new.shape == idx_ref.shape
        assert idx_new.cpu().tolist() == idx_ref.cpu().tolist()
        assert r_new._last_proto_slots == idx_new.detach().reshape(-1).cpu().tolist()

    # Check buffer data_ptrs unchanged
    ptrs_after = {
        name: int(buf.data_ptr())
        for name, buf in r_new.named_buffers()
        if name.startswith("proto_")
    }
    assert ptrs_after == ptrs_before

    # Check centroid/state parity
    max_diff = float((r_new.proto_centroids - r_ref.proto_centroids).abs().max().item())
    assert max_diff < 1e-5
    assert r_new.proto_counts.cpu().tolist() == r_ref.proto_counts.cpu().tolist()
    assert r_new.proto_filled.cpu().tolist() == r_ref.proto_filled.cpu().tolist()
    assert r_new.proto_locked.cpu().tolist() == r_ref.proto_locked.cpu().tolist()
    assert r_new.proto_probation.cpu().tolist() == r_ref.proto_probation.cpu().tolist()
    assert r_new.proto_claim_log == r_ref.proto_claim_log

    # Read-only path (update=False) parity + unchanged bank
    snap = r_new.proto_centroids.clone()
    keys_eval = torch.randn(32, d, device=device)
    ev_new = r_new.proto_assign(keys_eval, update=False)
    ev_ref = _reference_proto_assign(r_ref, keys_eval, update=False)
    assert ev_new.cpu().tolist() == ev_ref.cpu().tolist()
    assert r_new._last_proto_slots == ev_new.detach().reshape(-1).cpu().tolist()
    assert torch.equal(r_new.proto_centroids, snap)


@pytest.mark.parametrize("device", _devices())
def test_proto_assign_threshold_boundary_and_ties(device: torch.device) -> None:
    d = 16
    rc = RouterConfig(
        n_experts=4,
        mode="proto",
        sim_threshold=0.20,
        ema_beta=0.1,
        centroid_update="frozen",
        claim_block=1,
        probation_docs=0,
    )
    r_new = MoERouter(d, rc).to(device)
    r_ref = MoERouter(d, rc).to(device)

    e0 = torch.zeros(d, device=device)
    e0[0] = 1.0
    e1 = torch.zeros(d, device=device)
    e1[1] = 1.0
    for r in (r_new, r_ref):
        r.seed_centroid(0, e0, stage="s0", step=0, source="seed")

    # Near sim_threshold = 0.20 (clearly above and clearly below)
    above_sim = 0.201
    below_sim = 0.199
    k_above = above_sim * e0 + math.sqrt(1.0 - above_sim**2) * e1
    k_below = below_sim * e0 + math.sqrt(1.0 - below_sim**2) * e1
    keys = torch.stack([k_above, k_below], dim=0)

    idx_new = r_new.proto_assign(keys, update=True, stage="s0", step=1, source=["t0", "t1"])
    idx_ref = _reference_proto_assign(
        r_ref, keys, update=True, stage="s0", step=1, source=["t0", "t1"]
    )
    assert idx_new.cpu().tolist() == [[0], [1]]
    assert idx_new.cpu().tolist() == idx_ref.cpu().tolist()

    # Exact tie in update=False should pick lowest index (0)
    r_tie_new = MoERouter(d, rc).to(device)
    r_tie_ref = MoERouter(d, rc).to(device)
    for r in (r_tie_new, r_tie_ref):
        r.seed_centroid(0, e0, stage="s0", step=0, source="seed")
        r.seed_centroid(1, e1, stage="s0", step=0, source="seed")
    tie = (e0 + e1) / math.sqrt(2.0)
    ev_new = r_tie_new.proto_assign(tie.unsqueeze(0), update=False)
    ev_ref = _reference_proto_assign(r_tie_ref, tie.unsqueeze(0), update=False)
    assert ev_new.cpu().tolist() == [[0]]
    assert ev_new.cpu().tolist() == ev_ref.cpu().tolist()


@pytest.mark.parametrize("device", _devices())
def test_proto_assign_batch_invariant_reduction_order(device: torch.device) -> None:
    """Regression: B=2 must match B=1 and pre-T1-C reference mv reduction order."""
    d = 32
    c0 = torch.zeros(d, device=device)
    c0[:4] = torch.tensor([1.0, 2.0, 1.0, 3.0], device=device)
    c1 = torch.zeros(d, device=device)
    c1[:4] = torch.tensor([2.0, 1.0, 1.0, 3.0], device=device)
    q = torch.zeros(d, device=device)
    q[:4] = torch.tensor([1.0, 1.0, 1.0, 1.0], device=device)

    for update in (False, True):
        rc = RouterConfig(
            n_experts=2,
            mode="proto",
            centroid_update="frozen" if update else "ema",
        )
        r1 = MoERouter(d, rc).to(device)
        r2 = MoERouter(d, rc).to(device)
        r_ref = MoERouter(d, rc).to(device)
        for r in (r1, r2, r_ref):
            r.seed_centroid(0, c0, stage="s0", step=0, source="seed")
            r.seed_centroid(1, c1, stage="s0", step=0, source="seed")

        ptrs_before = {
            name: int(buf.data_ptr())
            for name, buf in r2.named_buffers()
            if name.startswith("proto_")
        }
        idx1 = r1.proto_assign(q.unsqueeze(0), update=update)
        idx2 = r2.proto_assign(q.unsqueeze(0).repeat(2, 1), update=update)
        idx_ref = _reference_proto_assign(r_ref, q.unsqueeze(0), update=update)
        expected = idx_ref.cpu().tolist()
        assert idx1.device == q.device
        assert idx2.device == q.device
        assert idx1.cpu().tolist() == expected
        assert idx2.cpu().tolist() == expected * 2
        assert r1._last_proto_slots == [expected[0][0]]
        assert r2._last_proto_slots == [expected[0][0], expected[0][0]]
        ptrs_after = {
            name: int(buf.data_ptr())
            for name, buf in r2.named_buffers()
            if name.startswith("proto_")
        }
        assert ptrs_after == ptrs_before


@pytest.mark.parametrize("device", _devices())
def test_proto_assign_probation_margin_fp64_threshold(device: torch.device) -> None:
    """Regression: probation_margin=0.78 must not round to FP32 0.7799999713897705."""
    d = 32
    rc = RouterConfig(
        n_experts=2,
        mode="proto",
        probation_docs=48,
        probation_margin=0.78,
    )
    e1 = torch.zeros(d, device=device)
    e1[1] = 1.0
    sim_f32 = float(torch.tensor(0.78, dtype=torch.float32).item())
    assert sim_f32 == pytest.approx(0.7799999713897705, rel=0.0, abs=0.0)
    q = torch.zeros(d, device=device)
    q[0] = math.sqrt(1.0 - sim_f32 * sim_f32)
    q[1] = sim_f32
    q = torch.nn.functional.normalize(q, dim=-1)

    for update in (False, True):
        r = MoERouter(d, rc).to(device)
        r.seed_centroid(0, q, stage="s0", step=0, source="seed")
        r.proto_probation[0] = 0
        r.seed_centroid(1, e1, stage="s0", step=0, source="seed")
        sim_to_prob = float(
            (r.proto_centroids[1].cpu() @ r._normalize(q.unsqueeze(0))[0].cpu()).item()
        )
        assert sim_to_prob == 0.7799999713897705
        assert sim_to_prob < 0.78

        idx = r.proto_assign(q.unsqueeze(0), update=update)
        assert idx.device == q.device
        assert idx.cpu().tolist() == [[0]]
        assert r._last_proto_slots == [0]
        assert int(r.proto_probation[1].item()) == 48

        if not update:
            idx2 = r.proto_assign(q.unsqueeze(0).repeat(2, 1), update=False)
            assert idx2.cpu().tolist() == [[0], [0]]
            assert r._last_proto_slots == [0, 0]


@pytest.mark.parametrize("device", _devices())
def test_proto_assign_zero_per_doc_gpu_item_syncs(
    device: torch.device, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device.type != "cuda":
        pytest.skip("GPU sync count check only applies to CUDA")
    d = 32
    rc = RouterConfig(
        n_experts=4,
        mode="proto",
        sim_threshold=0.20,
        ema_beta=0.1,
        reserve_replay_slot=1,
        replay_sources=("replay",),
    )
    router = MoERouter(d, rc).to(device)
    gpu_item_calls = 0
    orig_item = torch.Tensor.item

    def counting_item(self):
        nonlocal gpu_item_calls
        if self.device.type == "cuda":
            gpu_item_calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    keys = torch.randn(16, d, device=device)
    srcs = ["t0", "t1", "replay", "t2"] * 4
    router.proto_assign(keys, update=True, stage="s0", step=0, source=srcs)
    assert gpu_item_calls == 0

    router.proto_assign(keys, update=False)
    assert gpu_item_calls == 0


# ---------------------------------------------------------------------------
# 3. experts locking: bit-exact frozen_slots & data_ptr invariance
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "n_experts,cfg_kw",
    [
        (4, {"expert_ranks": (32, 16, 16, 16), "expert_alphas": (64.0, 32.0, 32.0, 32.0)}),
        (8, {"rank": 12, "alpha": 24.0}),
    ],
)
def test_experts_lock_bit_exact_and_ptrs(
    device: torch.device, n_experts: int, cfg_kw: dict
) -> None:
    torch.manual_seed(99)
    model = _DummyModel(n_layers=6, d=64, d_ff=128).to(device)
    cfg = ExpertConfig(n_experts=n_experts, split_layer=3, **cfg_kw)
    stack = ExpertStack(model, cfg).to(device)
    params = stack.expert_parameters()
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1)

    # Prime AdamW moments across all experts
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()

    frozen = {0, 2}
    selected = {1, 2, 3}  # includes leaked doc routed to frozen slot 2
    ptrs_before = [int(p.data_ptr()) for p in params]

    def snap_frozen():
        snaps = []
        for block in stack.blocks:
            unlocked = set(range(stack.n_experts)) - frozen
            for p, keep in block.unselected_slices(unlocked):
                st = opt.state[p]
                snaps.append(
                    (
                        p.detach()[keep].clone(),
                        st["exp_avg"].detach()[keep].clone(),
                        st["exp_avg_sq"].detach()[keep].clone(),
                    )
                )
        return snaps

    before = snap_frozen()
    for _ in range(3):
        for p in params:
            p.grad = torch.randn_like(p)
        zeroed = stack.zero_locked_grads(frozen)
        assert zeroed > 0
        stack.protect_unselected(opt, selected=selected, locked=frozen)
        opt.step()
        stack.restore_unselected(opt)
        assert stack._backups == []

    after = snap_frozen()
    assert [int(p.data_ptr()) for p in params] == ptrs_before
    max_diff = 0.0
    for (bw, bm, bv), (aw, am, av) in zip(before, after):
        max_diff = max(
            max_diff,
            float((bw - aw).abs().max().item()),
            float((bm - am).abs().max().item()),
            float((bv - av).abs().max().item()),
        )
    assert max_diff == 0.0

    # Verify index cache is populated and reused across steps
    assert len(stack._slice_idx_cache) > 0
    assert len(stack._backup_buf_cache) > 0
    cache_keys_before = {k: int(v.data_ptr()) for k, v in stack._backup_buf_cache.items()}
    for p in params:
        p.grad = torch.randn_like(p)
    stack.protect_unselected(opt, selected=selected, locked=frozen)
    stack.restore_unselected(opt)
    cache_keys_after = {k: int(v.data_ptr()) for k, v in stack._backup_buf_cache.items()}
    assert cache_keys_after == cache_keys_before


def test_experts_backup_buf_realloc_on_shape_change() -> None:
    model = _DummyModel(n_layers=4, d=32, d_ff=64)
    stack = ExpertStack(model, ExpertConfig(n_experts=4, split_layer=2, rank=8, alpha=16.0))
    params = stack.expert_parameters()
    opt = torch.optim.AdamW(params, lr=1e-3)
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    stack.protect_unselected(opt, selected={1}, locked={0})
    stack.restore_unselected(opt)

    # Simulate an optimizer state shape mismatch (reallocation guard)
    first_param = params[0]
    for key in list(stack._backup_buf_cache):
        if key[0] == id(first_param) and key[2] == "m":
            stack._backup_buf_cache[key] = torch.empty(1, dtype=first_param.dtype)
    stack.protect_unselected(opt, selected={1}, locked={0})
    stack.restore_unselected(opt)
    assert stack._backups == []
