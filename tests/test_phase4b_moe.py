"""Gate tests for the Phase 4b Adapter-MoE harness.

CPU-only and fast: every test uses the tiny ArmModel, synthetic fixtures or a
fake remote; the CLI smoke runs the tiny model over a small fixture corpus.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
for _entry in (REPO_ROOT / "src", TOOLS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import run_phase4b_moe as phase4b  # noqa: E402
from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import lora as cl_lora  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.cl import upload as cl_upload  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.moe import arms as moe_arms  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.moe import package as moe_package  # noqa: E402
from tmt3.moe import router as moe_router  # noqa: E402
from tmt3.moe import serving as moe_serving  # noqa: E402
from tmt3.moe import sleep as moe_sleep  # noqa: E402
from tmt3.moe import spawn as moe_spawn  # noqa: E402
from tmt3.moe import upload as moe_upload  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------
def _tiny_cfg(seed: int = 0):
    return cl_train.build_pretrain_config(
        substrate=cl_train.TINY_SUBSTRATE, seq_len=32, batch_size=4, seed=seed,
        out_dir="runs/test",
    )


def _random_expert_state(stack, expert: int, *, seed: int, scale: float = 0.05):
    generator = torch.Generator().manual_seed(int(seed))
    return {
        name: torch.randn(tensor.shape, generator=generator) * scale
        for name, tensor in stack.export_expert_state(expert).items()
    }


def _all_bit_equal(left, right) -> bool:
    keys = sorted(left)
    return keys == sorted(right) and all(
        bool(torch.equal(left[key], right[key])) for key in keys
    )


class _FakeRemote:
    repo_id = cl_upload.BASE_REPO

    def __init__(self):
        self.uploads = []
        self.set_latest_calls = 0

    def upload(self, manifest, blob):
        self.uploads.append((manifest, Path(blob)))
        return f"rev-{len(self.uploads)}"

    def set_latest(self, manifest):  # pragma: no cover - must never run
        self.set_latest_calls += 1
        raise AssertionError("Phase 4b upload must never call set_latest")


# ---------------------------------------------------------------------------
# 1. exact parameter counts
# ---------------------------------------------------------------------------
def test_param_counts_b1_r64_equals_four_r16_experts():
    full = moe_arms.expert_param_count(
        d_model=640, d_ff=1280, n_layers=12, rank=16
    )
    assert full == moe_arms.A3_ADAPTER_PARAMS == 2_088_960
    r64 = moe_arms.expert_param_count(d_model=640, d_ff=1280, n_layers=12, rank=64)
    assert r64 == moe_arms.B1_R64_PARAMS == 8_355_840 == 4 * full
    assert moe_arms.router_param_count(640, 4) == 2_564
    # Matched budget: b8 T4 and b4 x accum 2 rima are both 14,745,600 tokens.
    assert moe_arms.MATCHED_TOKENS == 14_745_600
    assert 8 * 1024 * 1_800 == 14_745_600
    assert 4 * 2 * 1024 * 1_800 == 14_745_600

    table = moe_arms.assert_param_contract()
    assert table["B1"]["expert_allocated"] == 4 * table["B0"]["expert_per_unit"]
    assert table["B0"]["expert_allocated"] == table["B2"]["expert_allocated"]
    assert table["B1"]["trainable_initial"] == 8_355_840


@requires_torch
def test_param_counts_measured_on_tiny_model():
    model = pretrain.ArmModel(_tiny_cfg())
    b0 = moe_arms.build_arm_stack(model, "B0", seed=0)
    assert b0.expert_parameter_count() == 4 * 17_408
    assert b0.router.num_parameters() == 32 * 4 + 4

    b1_model = pretrain.ArmModel(_tiny_cfg())
    b1 = moe_arms.build_arm_stack(b1_model, "B1", seed=0)
    assert b1.expert_parameter_count() == 4 * 17_408

    b3_model = pretrain.ArmModel(_tiny_cfg())
    b3 = moe_arms.build_arm_stack(b3_model, "B3", seed=0)
    assert b3.n_experts == 4
    assert b3.active_expert_count() == 1
    assert b3.expert_parameter_count() == 4 * 17_408
    assert b3.active_expert_parameter_count() == 17_408


# ---------------------------------------------------------------------------
# 2. router gradient flow + Switch auxiliary loss
# ---------------------------------------------------------------------------
@requires_torch
def test_router_gradient_flow_and_switch_aux_loss():
    torch.manual_seed(0)
    config = moe_router.RouterConfig(
        n_experts=4, top_k=1, warmup_steps=0, aux_alpha=0.01, capacity_factor=None
    )
    router = moe_router.MoERouter(8, config)
    pooled = torch.randn(6, 8, requires_grad=True)
    out = router.route(pooled, step=0)
    assert out.aux_loss is not None and out.aux_loss.requires_grad
    loss = (out.probs * torch.arange(4.0)).sum() + out.aux_loss
    loss.backward()
    assert router.proj.weight.grad is not None
    assert float(router.proj.weight.grad.norm()) > 0.0
    assert pooled.grad is not None and float(pooled.grad.norm()) > 0.0

    probs = out.probs.detach()
    assigned = out.top_idx[:, 0]
    fraction = torch.nn.functional.one_hot(assigned, 4).float().mean(0)
    expected = 0.01 * 4 * (fraction * probs.mean(0)).sum()
    assert torch.allclose(out.aux_loss.detach(), expected, atol=1e-7)

    # The aux loss alone still trains the router (the hard assignment is detached).
    router.zero_grad(set_to_none=True)
    aux = router.route(pooled.detach(), step=0).aux_loss
    aux.backward()
    assert router.proj.weight.grad is not None
    assert float(router.proj.weight.grad.norm()) > 0.0

    # Deterministic tie-breaking: exact ties keep the lower expert index.
    tied = torch.full((1, 4), 0.25)
    idx, weights = moe_router.topk_deterministic(tied, 1)
    assert idx.tolist() == [[0]]
    assert weights.tolist() == [[1.0]]
    idx2, _ = moe_router.topk_deterministic(torch.tensor([[0.1, 0.5, 0.2, 0.2]]), 2)
    assert idx2.tolist() == [[1, 2]]  # canonical ascending order

    # Warmup round-robin spreads documents instead of tie-breaking onto one.
    warm = moe_router.MoERouter(
        8, moe_router.RouterConfig(n_experts=4, top_k=1, warmup_steps=10)
    )
    out_warm = warm.route(torch.zeros(4, 8), step=0)
    assert out_warm.top_idx[:, 0].tolist() == [0, 1, 2, 3]

    # Capacity: 8 documents, K=4, factor 1.25 -> ceil(2.5) = 3 per expert.
    gates = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 8)
    masked, dropped, capacity = moe_router.capacity_mask(
        gates, torch.zeros(8, 1, dtype=torch.long), torch.ones(8, 1), 1.25
    )
    assert capacity == 3
    assert float(masked.sum()) == 3.0
    assert dropped == pytest.approx(1.0 - 3.0 / 8.0)


@requires_torch
def test_top2_ablation_keeps_static_gather_shapes():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2", seed=0, top_k=2)
    stack.set_step(0)
    ids = torch.randint(0, 256, (4, 32))
    out = model(ids)
    assert stack._top_idx.shape == (4, 2)
    assert stack._top_weights.shape == (4, 2)
    assert (stack._top_idx[:, 0] <= stack._top_idx[:, 1]).all()
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert stack.blocks[0].qkv_q_B.grad is not None


# ---------------------------------------------------------------------------
# 3. resident stack vs sequential single-LoRA parity
# ---------------------------------------------------------------------------
@requires_torch
def test_resident_stack_matches_single_lora_forward_and_backward():
    cfg = _tiny_cfg(seed=0)
    base = pretrain.ArmModel(cfg)
    adapters = cl_lora.attach_lora(base, rank=16, alpha=32.0, seed=7)
    generator = torch.Generator().manual_seed(3)
    lora_state = {
        name: torch.randn(tensor.shape, generator=generator) * 0.05
        for name, tensor in adapters.export_adapter_state().items()
    }
    adapters.hotswap_(lora_state)
    base.train()

    model = pretrain.ArmModel(cfg)
    model.load_state_dict(base.state_dict(), strict=False)
    stack = moe_experts.attach_adapter_moe(
        model,
        moe_experts.ExpertConfig(
            n_experts=2, max_experts=2, rank=16, alpha=32.0, top_k=1,
            routing="learned", warmup_steps=0, aux_alpha=0.0,
            capacity_factor=None, seed=11,
        ),
    )
    stack.hotswap_expert_(0, lora_state)
    stack.set_label_policy(0)
    model.train()

    ids = torch.randint(0, 256, (2, 17), generator=generator)
    out_ref = base(ids)
    out_moe = model(ids)
    assert torch.allclose(out_ref, out_moe, atol=1e-5, rtol=1e-5)

    readout = torch.randn(out_ref.shape, generator=generator)
    (out_ref * readout).sum().backward()
    (out_moe * readout).sum().backward()
    ref_named = {
        name[len("blocks.0."):]: param
        for name, param in adapters.named_parameters()
        if name.startswith("blocks.0.")
    }
    for name, param in stack.blocks[0].named_parameters():
        ref = ref_named[name]
        assert ref.grad is not None
        assert param.grad is not None
        assert torch.allclose(param.grad[0], ref.grad, atol=1e-6, rtol=1e-5), name
        # The unrouted expert receives no gradient.
        assert float(param.grad[1].abs().max()) == 0.0


@requires_torch
def test_resident_stack_compiles_fullgraph_and_matches_eager():
    if not hasattr(torch, "compile"):
        pytest.skip("this torch has no torch.compile")
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2", seed=0)
    stack.set_step(20)  # warmup partly annealed: the aux loss is live
    ids = torch.randint(0, 256, (4, 32))
    targets = torch.randint(0, 256, (4, 32))
    with torch.no_grad():
        eager = model(ids)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    out = compiled(ids)
    assert torch.allclose(out, eager, atol=1e-5, rtol=1e-5)
    loss = torch.nn.functional.cross_entropy(
        out.reshape(-1, out.shape[-1]), targets.reshape(-1)
    ) + stack.pop_aux_loss()
    loss.backward()
    assert all(p.grad is not None for p in stack.router.parameters())
    assert float(stack.blocks[0].qkv_q_B.grad.norm()) > 0.0
    # A different warmup step reuses the same static graph.
    stack.set_step(21)
    compiled(ids)


# ---------------------------------------------------------------------------
# 4. B0 task isolation
# ---------------------------------------------------------------------------
@requires_torch
def test_b0_task_isolation_training_t2_leaves_t1_expert_bit_unchanged():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B0", seed=0)
    optimizer, report = moe_arms.build_moe_optimizer(stack, "B0")
    assert report["reset_optimizer"] is True and report["moments_zero"] is True
    snapshots = {
        expert: stack.export_expert_state(expert) for expert in range(4)
    }

    generator = torch.Generator().manual_seed(0)
    inputs = torch.randint(0, 256, (4, 32), generator=generator)
    targets = torch.randint(0, 256, (4, 32), generator=generator)
    stack.set_step(0)
    stack.set_labels(torch.full((4,), 2, dtype=torch.long))
    loss, _ = phase4b._forward_loss_moe(
        model, inputs.numpy(), targets.numpy(), torch.device("cpu"), False
    )
    (loss + stack.pop_aux_loss()).backward()
    assert float(stack.blocks[0].qkv_q_A.grad[1].abs().max()) == 0.0
    stack.protect_unselected(optimizer, selected={2})
    optimizer.step()
    stack.restore_unselected(optimizer)

    for expert in (0, 1, 3):
        assert _all_bit_equal(stack.export_expert_state(expert), snapshots[expert])
    assert not _all_bit_equal(stack.export_expert_state(2), snapshots[2])
    # The router is not trained by oracle routing.
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0
               for p in stack.router.parameters())


# ---------------------------------------------------------------------------
# 5. surprise spawn: trigger, symmetry breaking, lineage
# ---------------------------------------------------------------------------
@requires_torch
def test_surprise_spawn_trigger_symmetry_breaking_and_lineage():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3", seed=0)
    spawner = moe_spawn.SurpriseSpawner(
        moe_spawn.SpawnConfig(
            delta_bpb=0.1, min_consecutive=2, max_experts=4,
            symmetry_noise=0.05, ema_beta=0.5, cooldown_docs=0,
        ),
        stack,
        seed=0,
    )
    parent_state = stack.export_expert_state(0)
    spawner.observe([1.0], stage="T1", step=0)  # prime the EMA
    events = spawner.observe([1.0, 5.0, 6.0], stage="T1", step=0)
    assert len(events) == 1
    event = events[0]
    assert event.expert_id == 1 and event.parent_expert == 0
    assert event.trigger.startswith("surprise>")
    meta = stack.expert_metadata(1)
    assert meta["parent_expert"] == 0
    assert "surprise" in meta["spawn_trigger"]
    assert meta["trust_tier"] == "T1"
    assert "T1" in meta["task_history"]
    assert meta["status"] == "spawned"
    new_state = stack.export_expert_state(1)
    assert any(
        not torch.equal(new_state[name], parent_state[name]) for name in parent_state
    ), "spawn must break the parent symmetry"
    assert _all_bit_equal(stack.export_expert_state(0), parent_state)
    assert stack.active_expert_count() == 2

    # A calm stream spawns nothing.
    assert spawner.observe([1.0, 1.0, 1.0], stage="T2", step=1) == []

    # Filling the remaining slots then refuses further spawns.
    for _ in range(2):
        spawner.observe([1.0], stage="T2", step=2)
        spawner.observe([100.0, 100.0], stage="T2", step=2)
    assert stack.active_expert_count() == 4
    spawner.observe([1.0], stage="T3", step=3)
    before = spawner.refusals
    spawner.observe([1000.0, 1000.0], stage="T3", step=3)
    assert spawner.refusals > before


@requires_torch
def test_spawn_symmetry_noise_follows_tensor_device_and_is_deterministic(monkeypatch):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3", seed=0)
    spawner = moe_spawn.SurpriseSpawner(
        moe_spawn.SpawnConfig(symmetry_noise=0.05), stack, seed=3
    )
    parent_state = stack.export_expert_state(0)

    # CPU values are bit-identical to the original single CPU generator stream:
    # same seed, same state order, same distribution and scale.
    expected_generator = torch.Generator().manual_seed(3 + 7919 * 0)
    expected = {}
    for name, tensor in parent_state.items():
        value = tensor.detach().float()
        std = float(value.std()) if value.numel() > 1 else 0.0
        scale = max(std, 1e-3) * 0.05
        expected[name] = (
            value + torch.randn(value.shape, generator=expected_generator) * scale
        ).to(dtype=tensor.dtype)
    first = spawner._perturb(parent_state, 0)
    second = spawner._perturb(parent_state, 0)
    for name in parent_state:
        assert torch.equal(first[name], expected[name]), name
        assert torch.equal(first[name], second[name]), name

    real_randn = torch.randn
    real_generator = torch.Generator
    requested: list[tuple[str, torch.device]] = []

    def recording_randn(*args, **kwargs):
        requested.append(("randn", torch.device(kwargs.get("device", "cpu"))))
        return real_randn(*args, **kwargs)

    def recording_generator(*args, **kwargs):
        requested.append(("generator", torch.device(kwargs.get("device", "cpu"))))
        return real_generator(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", recording_randn)
    monkeypatch.setattr(torch, "Generator", recording_generator)
    spawner._perturb(parent_state, 0)
    assert requested
    assert all(device == torch.device("cpu") for _, device in requested)

    # Simulated CUDA tensor: the fake reports cuda while the recorded torch
    # calls must request cuda (the real generator stays CPU so no CUDA is
    # needed to run the test).
    class _FakeTensor:
        def __init__(self, shape, device):
            self.shape = tuple(shape)
            self.device = torch.device(device)
            self.dtype = torch.float32

        def detach(self):
            return self

        def float(self):
            return self

        def numel(self):
            return 1

        def std(self):  # pragma: no cover - numel() == 1 skips it
            return 1.0

        def __add__(self, other):
            return self

        def to(self, dtype=None, device=None):
            return self

    cuda_requested: list[tuple[str, torch.device]] = []

    def cuda_randn(*args, **kwargs):
        cuda_requested.append(("randn", torch.device(kwargs["device"])))
        return real_randn(*args, generator=kwargs["generator"])

    def cuda_generator(*args, **kwargs):
        cuda_requested.append(("generator", torch.device(kwargs["device"])))
        return real_generator()

    monkeypatch.setattr(torch, "randn", cuda_randn)
    monkeypatch.setattr(torch, "Generator", cuda_generator)
    fake_state = {
        "qkv_q_A": _FakeTensor((2, 3), "cuda"),
        "qkv_q_B": _FakeTensor((4, 2), "cuda"),
    }
    spawner._perturb(fake_state, 1)
    assert cuda_requested
    assert all(device == torch.device("cuda") for _, device in cuda_requested)
    # One generator per device, shared by both tensors living on it.
    assert sum(1 for kind, _ in cuda_requested if kind == "generator") == 1


# ---------------------------------------------------------------------------
# 6. sleep verifier gate
# ---------------------------------------------------------------------------
@requires_torch
def test_sleep_verifier_gate_accept_reject_quarantine():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3", seed=0)
    store = moe_sleep.EpisodicSlotStore()
    for expert, tier in ((1, "T2"), (2, "T2"), (3, "T1")):
        stack.activate_expert(expert)
        stack.set_expert_metadata(
            expert, parent_expert=0, created_stage="T1", status="spawned",
            trust_tier="T1",
        )
        stack.record_parent_state(expert)
        stack.hotswap_expert_(
            expert, _random_expert_state(stack, expert, seed=expert)
        )
        store.add(
            stage="T1", step=0, expert_id=expert, source="task", loss_bpb=1.0,
            surprise_bpb=0.5, trust_tier=tier, payload_sha256="a" * 64,
        )
    consolidator = moe_sleep.SleepConsolidator(
        stack,
        store,
        moe_sleep.SleepConfig(
            min_trust_tier="T2", promote_delta_bpb=0.01, regression_tol_bpb=0.0,
            max_promotions=1, max_rollbacks=1, max_candidates=4,
            max_gate_bytes=10_000,
        ),
    )
    gate_calls: list[int] = []

    def gate(expert: int, stage: str):
        gate_calls.append(expert)
        if expert == 1:
            return {"delta_bpb": -0.05, "prior_delta_bpb": {}, "gate_bytes": 1000}
        if expert == 2:
            return {
                "delta_bpb": -0.05, "prior_delta_bpb": {"T1": 0.2},
                "gate_bytes": 1000,
            }
        return {"delta_bpb": -0.05, "prior_delta_bpb": {}, "gate_bytes": 1000}

    report = consolidator.run("T1", gate)
    verdicts = {v["expert_id"]: v["decision"] for v in report.verdicts}
    assert verdicts == {1: "promoted", 2: "rolled_back", 3: "quarantined"}
    assert 3 not in gate_calls  # trust filter runs before the verifier
    assert stack.expert_metadata(1)["status"] == "promoted"
    assert stack.expert_metadata(1)["trust_tier"] == "T2"
    assert stack.expert_metadata(2)["status"] == "rolled_back"
    assert float(stack.active_mask[2]) == 0.0
    assert _all_bit_equal(
        stack.export_expert_state(2), stack.export_expert_state(0)
    ), "rollback restores the parent snapshot"
    assert stack.expert_metadata(3)["status"] == "quarantined"
    assert store.records(expert_id=2)[0].status == "quarantined"
    assert report.counts()["promoted"] == 1
    assert report.counts()["rolled_back"] == 1


@requires_torch
def test_episodic_store_is_append_only():
    store = moe_sleep.EpisodicSlotStore()
    store.add(stage="T1", step=0, expert_id=0, source="task", loss_bpb=1.0,
              surprise_bpb=0.0, trust_tier="T2", payload_sha256="b" * 64)
    record = store.records()[0]
    with pytest.raises(ValueError):
        store.append(record)  # same slot id: append-only
    assert store.quarantine([record.slot_id]) == 1
    assert store.records()[0].status == "quarantined"


# ---------------------------------------------------------------------------
# 7. adapter package + guarded upload
# ---------------------------------------------------------------------------
@requires_torch
def test_adapter_package_roundtrip_and_hash_guard(tmp_path):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2", seed=0)
    stack.hotswap_expert_(2, _random_expert_state(stack, 2, seed=5))
    stack.set_expert_metadata(2, parent_expert=0, spawn_trigger="surprise>x",
                              trust_tier="T1", task_history=["T1"])
    path = tmp_path / "package.npz"
    summary = moe_package.save_adapter_package(
        path,
        stack=stack,
        base_checkpoint={"tag": "base", "sha256": "c" * 64},
        lora_config={"rank": 16, "alpha": 32.0},
        tag="phase4b-b2-s0",
        arm="B2",
        seed=0,
    )
    assert path.is_file() and summary["experts"] == [0, 1, 2, 3]
    loaded = moe_package.load_adapter_package(path)
    assert loaded.metadata[2].parent_expert == 0
    assert loaded.metadata[2].spawn_trigger == "surprise>x"
    assert loaded.metadata[2].trust_tier == "T1"
    assert loaded.metadata[2].task_history == ("T1",)
    for expert in loaded.expert_ids():
        expected = {
            name: tensor.detach().numpy()
            for name, tensor in stack.export_expert_state(expert).items()
        }
        assert set(loaded.experts[expert]) == set(expected)
        for name, array in expected.items():
            assert np.array_equal(loaded.experts[expert][name], array)

    # Any tensor tampering is caught by the recorded weights sha256.
    payload = hub.load_checkpoint(path)
    tampered = dict(payload.params)
    first = sorted(k for k in tampered if k.startswith("moe.expert2."))[0]
    tampered[first] = tampered[first] + 1.0
    bad_path = tmp_path / "tampered.npz"
    hub.save_checkpoint(
        bad_path,
        params=tampered,
        optimizer=payload.optimizer,
        rng=np.random.default_rng(0),
        stream_pos=payload.stream_pos,
        step=payload.step,
        extra_state=payload.extra_state,
    )
    with pytest.raises(moe_package.PackageCorruptionError):
        moe_package.load_adapter_package(bad_path)


@requires_torch
def test_hf_upload_guard_refuses_base_latest_and_phase4a(tmp_path):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2", seed=0)
    path = tmp_path / "package.npz"
    moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "d" * 64},
        lora_config={"rank": 16}, tag="phase4b-b2-s0", arm="B2", seed=0,
    )
    remote = _FakeRemote()
    result = moe_upload.guarded_upload_phase4b(
        remote, path, tag="phase4b-b2-s0", arm="B2", seed=0,
        hub_dir=tmp_path / "hub",
    )
    assert result["uploaded"] is True
    assert result["set_latest_called"] is False
    assert result["adapter_only"] is True
    assert len(remote.uploads) == 1
    assert remote.uploads[0][0].tag == "phase4b-b2-s0"
    assert remote.set_latest_calls == 0

    before = len(remote.uploads)
    for bad_tag, kwargs in [
        (cl_upload.BASE_TAG, {}),
        ("phase3-base-window-61035", {}),
        ("latest", {}),
        ("refs/latest.json", {}),
        ("phase4a-a3-s0", {}),
        ("phase4b-b2-s0-never", {}),
        ("phase4b-b2", {}),
        ("other-b2-s0", {}),
        ("phase4b-a3-s0", {}),
        ("phase4b-b2-s0", {"arm": "B2", "seed": 1}),
        ("phase4b-b2-s0", {"arm": "B3", "seed": 0}),
    ]:
        with pytest.raises(moe_upload.Phase4bUploadGuardError):
            moe_upload.guarded_upload_phase4b(
                remote, path, tag=bad_tag, hub_dir=tmp_path / "hub", **kwargs
            )
    with pytest.raises(moe_upload.Phase4bUploadGuardError):
        moe_upload.refuse_phase4b_path("refs/latest.json")
    assert len(remote.uploads) == before
    assert remote.set_latest_calls == 0

    # An adapter-only namespace may not smuggle base weights.
    smuggled = tmp_path / "smuggled.npz"
    hub.save_checkpoint(
        smuggled,
        params={"frontend.embedding.weight": np.ones((4, 4), dtype=np.float32)},
        optimizer={"x::m": np.zeros(1, dtype=np.float32)},
        rng=np.random.default_rng(0), stream_pos=0, step=0,
        extra_state={
            "phase": "phase4b", "checkpoint_kind": "adapter",
            "experts": [{"expert_id": 0}],
            "base_checkpoint": {"sha256": "e" * 64}, "arm": "B2", "seed": 0,
        },
    )
    with pytest.raises(moe_upload.Phase4bUploadGuardError):
        moe_upload.guarded_upload_phase4b(
            remote, smuggled, tag="phase4b-b2-s0", hub_dir=tmp_path / "hub"
        )


# ---------------------------------------------------------------------------
# 8. serving merge
# ---------------------------------------------------------------------------
@requires_torch
def test_merge_adapter_for_serving_parity_and_base_untouched():
    model = pretrain.ArmModel(_tiny_cfg(seed=1))
    stack = moe_arms.build_arm_stack(model, "B2", seed=0)
    stack.hotswap_expert_(2, _random_expert_state(stack, 2, seed=9))
    stack.set_label_policy(2)
    # One document keeps the capacity filter (ceil(1.25 * B / K)) from dropping
    # the assignment; a dropped document has weight 0 by design.
    ids = torch.randint(0, 256, (1, 23))
    with torch.no_grad():
        hooked = model(ids)
    base_snapshot = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("moe.")
    }
    served = moe_serving.merge_adapter_for_serving(model, 2)
    with torch.no_grad():
        merged = served(ids)
    assert torch.allclose(hooked, merged, atol=1e-4, rtol=1e-4)
    for name, param in model.named_parameters():
        if name.startswith("moe."):
            continue
        assert torch.equal(param.detach(), base_snapshot[name]), name
    assert (
        served.model.frontend.embedding.weight.data_ptr()
        != model.frontend.embedding.weight.data_ptr()
    )
    with pytest.raises(IndexError):
        moe_serving.merge_adapter_for_serving(model, 4)
    # An inactive expert cannot be served.
    b3_model = pretrain.ArmModel(_tiny_cfg(seed=1))
    b3 = moe_arms.build_arm_stack(b3_model, "B3", seed=0)
    assert b3.active_expert_count() == 1
    with pytest.raises(ValueError):
        moe_serving.merge_adapter_for_serving(b3_model, 1)


@requires_torch
def test_merge_adapter_for_serving_follows_input_device_and_keeps_base_frozen(
    monkeypatch,
):
    model = pretrain.ArmModel(_tiny_cfg(seed=1))
    stack = moe_arms.build_arm_stack(model, "B2", seed=0)
    stack.hotswap_expert_(2, _random_expert_state(stack, 2, seed=9))
    stack.set_label_policy(2)
    ids = torch.randint(0, 256, (1, 23))
    with torch.no_grad():
        hooked = model(ids)
    base_snapshot = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("moe.")
    }
    reference = next(model.parameters())

    # Record the scratch model's device/dtype move: on CPU the served model is
    # on CPU either way, so this asserts the code requests the source device.
    moves: list[tuple[torch.device, object]] = []
    real_to = torch.nn.Module.to

    def recording_to(module, *args, **kwargs):
        if kwargs.get("device") is not None or kwargs.get("dtype") is not None:
            moves.append(
                (torch.device(kwargs.get("device", "cpu")), kwargs.get("dtype"))
            )
        return real_to(module, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", recording_to)
    served = moe_serving.merge_adapter_for_serving(model, 2)
    with torch.no_grad():
        merged = served(ids)
    assert torch.allclose(hooked, merged, atol=1e-4, rtol=1e-4)
    assert (reference.device, reference.dtype) in moves
    for param in served.model.parameters():
        assert param.device == reference.device
        assert param.dtype == reference.dtype
    for name, param in model.named_parameters():
        if name.startswith("moe."):
            continue
        assert torch.equal(param.detach(), base_snapshot[name]), name


# ---------------------------------------------------------------------------
# slot hot-swap contract
# ---------------------------------------------------------------------------
@requires_torch
def test_slot_hotswap_preserves_identity_and_serves_the_right_expert():
    model = pretrain.ArmModel(_tiny_cfg())
    reference_model = pretrain.ArmModel(_tiny_cfg())
    reference_model.load_state_dict(model.state_dict())
    stack = moe_arms.build_arm_stack(model, "B2", seed=0, slot_count=2)
    reference = moe_arms.build_arm_stack(reference_model, "B2", seed=0)

    before = {
        name: (id(param), param.data_ptr(), tuple(param.shape), param.dtype)
        for name, param in stack.named_parameters()
    }
    ids = torch.randint(0, 256, (1, 19))
    for expert in (1, 3, 1):
        stack.set_label_policy(expert)
        with torch.no_grad():
            out = model(ids)
        slot = int(stack.slots.slot_of[expert].item())
        assert slot >= 0 and stack.slots.assignment[slot] == expert
        # Same expert weights served from a resident stack give the same output.
        reference.hotswap_expert_(expert, stack.slots.host[expert])
        reference.set_label_policy(expert)
        with torch.no_grad():
            expected = reference_model(ids)
        assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)
    after = {
        name: (id(param), param.data_ptr(), tuple(param.shape), param.dtype)
        for name, param in stack.named_parameters()
    }
    assert before == after
    assert stack.slots.swaps >= 2


# ---------------------------------------------------------------------------
# CLI dry-run / prereg / tiny smoke
# ---------------------------------------------------------------------------
def _text(seed: int, n: int) -> bytes:
    rng = np.random.default_rng(int(seed))
    alphabet = np.frombuffer(
        b"abcdefghijklmnopqrstuvwxyz      ,.;:!?0123456789", dtype=np.uint8
    )
    return bytes(rng.choice(alphabet, size=int(n)))


def _write_fixture_corpus(root: Path) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("t1.txt", "t2.txt", "t3.txt")):
        docs = [_text(100 + i * 100 + j, 400) for j in range(9)]
        docs.append(_text(100 + i * 100 + 99, 130_000))
        (root / name).write_bytes(b"\n\n".join(docs))
    (root / "fw_replay.txt").write_bytes(
        b"\n\n".join(_text(500 + i, 400) for i in range(3))
    )
    (root / "fw_retain_eval.txt").write_bytes(_text(600, 130_000))
    (root / "synth_train.txt").write_bytes(
        b"card|f1|T1|The sky is blue on clear days.\n"
        b"card|f2|T2|Copper conducts electricity well.\n"
        b"card|f3|T3|Ice melts at zero degrees.\n"
    )
    (root / "synth_fact_eval.txt").write_bytes(
        b"card|f9|T1|Water boils at one hundred degrees.\n"
        b"query|q1|f9|exact_span|The boiling point fact: |one hundred degrees\n"
        b"query|q2|f9|generation|Say: |one hundred degrees\n"
    )
    names = (
        "t1.txt", "t2.txt", "t3.txt", "fw_replay.txt", "fw_retain_eval.txt",
        "synth_train.txt", "synth_fact_eval.txt",
    )
    (root / "phase4a_manifest.json").write_text(
        json.dumps({"files": {n: {"bytes": (root / n).stat().st_size} for n in names}}),
        encoding="utf-8",
    )
    return root


def _write_fixture_probes(root: Path) -> tuple[Path, Path]:
    root = Path(root)
    eval_dir = root / "eval"
    shift_dir = root / "eval_shift"
    for directory, count, base in ((eval_dir, 2, 900), (shift_dir, 1, 950)):
        directory.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (directory / f"probe_{i}.txt").write_bytes(_text(base + i, 130_000))
        (directory / "manifest.json").write_text(
            json.dumps({"files": count}), encoding="utf-8"
        )
    return eval_dir, shift_dir


@pytest.fixture()
def fixture_corpus(tmp_path):
    return _write_fixture_corpus(tmp_path / "corpus")


@pytest.fixture()
def fixture_probes(tmp_path):
    return _write_fixture_probes(tmp_path / "probes")


def test_cli_dry_run_prereg_hash_is_deterministic_and_complete(
    fixture_corpus, fixture_probes, capsys
):
    eval_dir, shift_dir = fixture_probes
    argv = [
        "--dry-run", "--json", "--arm", "B2", "--seed", "0", "--tiny-model",
        "--data-dir", str(fixture_corpus),
        "--eval-dir", str(eval_dir), "--eval-shift-dir", str(shift_dir),
    ]
    assert phase4b.main(argv) == 0
    first = json.loads(capsys.readouterr().out)
    assert phase4b.main(argv) == 0
    second = json.loads(capsys.readouterr().out)
    assert first["prereg_hash"] == second["prereg_hash"]
    assert first["prereg_hash"] == hash_payload(first["prereg"])
    payload = first["prereg"]
    assert set(payload["arms"]) == {"B0", "B1", "B2", "B3"}
    assert payload["arms"]["B1"]["rank"] == 64
    assert payload["arms"]["B3"]["spawn"]["delta_bpb"] == 0.25
    assert payload["arms"]["B3"]["sleep"]["min_trust_tier"] == "T2"
    assert payload["spawn"]["delta_bpb"] == 0.25
    assert payload["sleep"]["max_gate_bytes"] == 360_000
    assert payload["schedule"]["eval_points"] == list(phase4b.EVAL_POINTS)
    assert payload["data"]["manifest_sha256"] is not None
    assert payload["matched_budget"]["tokens"] == 14_745_600
    assert payload["optimizer_reset"]["reset_optimizer"] is True
    assert payload["routing"]["top_k"] == 1
    assert payload["routing"]["replay_routing"] == "free"
    assert first["resolved"]["tiny_model"] is True
    assert first["resolved"]["substrate"]["d_model"] == 32
    assert first["param_counts"]["expert_per_unit"] == 17_408

    # Pre-registration is sensitive to the arm choice.
    assert phase4b.main([
        "--print-prereg-hash", "--arm", "B1", "--tiny-model",
        "--data-dir", str(fixture_corpus), "--eval-dir", str(eval_dir),
        "--eval-shift-dir", str(shift_dir),
    ]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("prereg_hash = ")
    assert first["prereg_hash"] not in line
    assert phase4b.main([
        "--print-prereg-hash", "--arm", "B3", "--tiny-model",
        "--data-dir", str(fixture_corpus), "--eval-dir", str(eval_dir),
        "--eval-shift-dir", str(shift_dir),
    ]) == 0
    assert capsys.readouterr().out.strip().startswith("prereg_hash = ")

    # The full (non-tiny) run resolves the matched 8,192-token batch / 1,800 steps.
    assert phase4b.main([
        "--dry-run", "--json", "--arm", "B2",
        "--data-dir", str(fixture_corpus), "--eval-dir", str(eval_dir),
        "--eval-shift-dir", str(shift_dir),
    ]) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["resolved"]["tiny_model"] is False
    assert full["resolved"]["substrate"]["d_model"] == 640
    assert full["resolved"]["effective_batch_tokens"] == 8192
    assert full["resolved"]["total_planned_steps"] == 1800


@requires_torch
def test_cli_tiny_smoke_runs_the_moe_pipeline(
    fixture_corpus, fixture_probes, tmp_path, capsys
):
    eval_dir, shift_dir = fixture_probes
    run_dir = tmp_path / "run"
    out = tmp_path / "b2.json"
    argv = [
        "--arm", "B2", "--smoke-steps", "1", "--max-steps", "1",
        "--data-dir", str(fixture_corpus),
        "--eval-dir", str(eval_dir), "--eval-shift-dir", str(shift_dir),
        "--run-dir", str(run_dir), "--out", str(out),
    ]
    assert phase4b.main(argv) == 0
    assert "COMPLETED" in capsys.readouterr().out
    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["status"] == "COMPLETED"
    assert artifact["arm"] == "B2"
    assert artifact["prereg_hash"] == hash_payload(artifact["prereg"])
    assert artifact["provenance"]["substrate"]["config"]["d_model"] == 32
    assert artifact["training"]["optimizer"]["reset_optimizer"] is True
    assert artifact["training"]["optimizer"]["moments_zero"] is True
    assert artifact["training"]["optimizer"]["param_elements"] == (
        4 * 17_408 + (32 * 4 + 4)
    )
    assert artifact["training"]["phase3_optimizer_loaded"] is False
    assert artifact["moe"]["active_experts"] == 4
    assert set(artifact["eval"]) >= set(phase4b.EVAL_POINTS)
    for stage in phase4b.EVAL_POINTS:
        point = artifact["eval"][stage]
        assert point["T1_eval"]["status"] == "MEASURED"
        assert point["probes_eval"]["status"] == "MEASURED"
        assert point["fw_retain_eval"]["status"] == "MEASURED"
        assert point["synth_fact_eval"]["status"] == "MEASURED"
    assert artifact["derived"]["ACQUIRE"]["T1"] is not None
    # Adapter packages were saved (after T1 and the final boundary).
    assert len(artifact["checkpoints"]) >= 2
    for entry in artifact["checkpoints"]:
        assert Path(entry["path"]).is_file()
        loaded = moe_package.load_adapter_package(entry["path"])
        assert loaded.metadata


@requires_torch
def test_cli_slot_hotswap_smoke(fixture_corpus, fixture_probes, tmp_path, capsys):
    eval_dir, shift_dir = fixture_probes
    out = tmp_path / "b0_slots.json"
    argv = [
        "--arm", "B0", "--smoke-steps", "1", "--max-steps", "1",
        "--slot-count", "2",
        "--data-dir", str(fixture_corpus),
        "--eval-dir", str(eval_dir), "--eval-shift-dir", str(shift_dir),
        "--run-dir", str(tmp_path / "run"), "--out", str(out),
    ]
    assert phase4b.main(argv) == 0
    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["moe"]["slot_count"] == 2
    assert artifact["moe"]["slot_swaps"] >= 1
    assert artifact["checkpoints"] == []  # packages need resident mode


# ---------------------------------------------------------------------------
# 12. dropless capacity + proto arms (post-audit fixes)
# ---------------------------------------------------------------------------
@requires_torch
def test_capacity_none_is_dropless_while_legacy_125_still_drops():
    # All 8 documents route to expert 0.
    probs = torch.zeros(8, 4)
    probs[:, 0] = 1.0
    idx, weights = moe_router.topk_deterministic(probs, 1)

    masked, dropped, capacity = moe_router.capacity_mask(probs, idx, weights, None)
    assert capacity == 8                       # capacity = batch size
    assert float(dropped) == 0.0                # nothing silently dropped
    assert float(masked.sum()) == 8.0

    # Opt-in legacy capacity factor reproduces the old ceil(1.25 * B / K) = 3.
    masked, dropped, capacity = moe_router.capacity_mask(probs, idx, weights, 1.25)
    assert capacity == 3
    assert float(dropped) == pytest.approx(5 / 8)
    assert float(masked.sum()) == 3.0

    # And through the full route() path (default is now dropless).
    router = moe_router.MoERouter(8, moe_router.RouterConfig(n_experts=4))
    out = router.route(torch.randn(8, 8), labels=torch.zeros(8, dtype=torch.long))
    assert out.capacity == 8
    assert float(out.dropped_fraction) == 0.0


@requires_torch
def test_b2_proto_routes_orthogonal_clusters_without_aux_and_keeps_data_ptrs():
    config = moe_router.RouterConfig(
        n_experts=8, mode="proto", sim_threshold=0.9, ema_beta=0.9
    )
    router = moe_router.MoERouter(16, config)
    torch.manual_seed(0)
    # Eight well-separated clusters: one direction repeated per cluster.
    basis = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
    keys = torch.cat([basis[i] + 0.01 * torch.randn(3, 16) for i in range(4)])
    keys = torch.nn.functional.normalize(keys, dim=-1)

    ptr = router.proto_centroids.data_ptr()
    counts_ptr = router.proto_counts.data_ptr()
    assignment = router.proto_assign(keys).reshape(-1).tolist()
    # Each of the four clusters owns a distinct slot.
    for cluster in range(4):
        slots = assignment[cluster * 3 : (cluster + 1) * 3]
        assert len(set(slots)) == 1
    assert len(set(assignment)) == 4
    # In-place writes never reallocate the bank.
    assert router.proto_centroids.data_ptr() == ptr
    assert router.proto_counts.data_ptr() == counts_ptr

    # No Switch aux loss in proto mode.
    out = router.route(torch.randn(4, 16))
    assert out.aux_loss is None
    assert out.capacity == 4 and float(out.dropped_fraction) == 0.0


def test_legacy_arm_set_is_pinned_for_prereg_hashes():
    # ARMS is hashed into every prereg payload; it must stay the legacy four.
    assert moe_arms.ARMS == ("B0", "B1", "B2", "B3")
    assert set(moe_arms.EXTRA_ARMS).isdisjoint(moe_arms.ARMS)
    assert moe_arms.ALL_ARMS == moe_arms.ARMS + moe_arms.EXTRA_ARMS
    assert moe_arms.display_name("B2_PROTO") == "B2_proto"


@requires_torch
def test_b2_proto_stage_logs_per_source_histograms(fixture_corpus):
    from tmt3.cl import data as cl_data

    cfg = phase4b.Phase4bConfig(
        arm="B2_proto", device="cpu", precision="fp32", batch_size=4,
        grad_accum=1, steps_per_task=1, smoke_steps=1,
        data_dir=str(fixture_corpus),
    )
    corpus = cl_data.load_corpus(Path(fixture_corpus), verify_disjoint=True)
    model = cl_train.build_model(
        cl_train.build_pretrain_config(
            substrate=cfg.substrate, seq_len=cfg.seq_len,
            batch_size=cfg.batch_size, seed=cfg.seed, out_dir="runs/test",
        ),
        device=torch.device("cpu"),
    )
    stack = moe_arms.build_arm_stack(model, cfg.arm_norm, seed=0)
    optimizer, _ = moe_arms.build_moe_optimizer(stack, cfg.arm_norm)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    state = phase4b._TrainState(
        optimizer=optimizer, optimizer_report={}, params=params,
        stack=stack, grad_clip=1.0,
    )
    report = phase4b._train_stage_moe(
        cfg, model, model, corpus, state, stage_index=0, steps=1,
        device=torch.device("cpu"),
    )
    router = report["router"]
    assert set(router["source_routing"]) == set(cl_data.SOURCE_ORDER)
    assert sum(v["total"] for v in router["source_routing"].values()) == 4
    assert router["dropped_fraction_mean"] == 0.0
    assert router["capacity"] == 4
    assert router["proto"]["mode"] == "proto"


@requires_torch
def test_eval_routes_synth_and_fw_slot_probes_before_scoring_and_restores(
    monkeypatch, tmp_path
):
    class _FakeCorpus:
        fw_retain_bytes = b"fw retain eval bytes"
        synth_eval_file_bytes = b"synth fact eval bytes"
        synth_eval_cards = {}
        synth_eval_queries = []
        task_bytes = {
            "T1": b"T1 eval bytes",
            "T2": b"T2 eval bytes",
            "T3": b"T3 eval bytes",
        }

        def task_eval_bytes(self, task):
            return self.task_bytes[task]

    eval_dir = tmp_path / "eval"
    shift_dir = tmp_path / "eval_shift"
    eval_dir.mkdir()
    shift_dir.mkdir()
    (eval_dir / "probe.txt").write_bytes(b"probe eval bytes")
    (shift_dir / "probe.json").write_bytes(b"probe shift bytes")
    cfg = phase4b.Phase4bConfig(
        arm="B2_PROTO",
        seed=0,
        device="cpu",
        precision="fp32",
        tiny_model=True,
        data_dir=str(tmp_path),
        eval_dir=str(eval_dir),
        eval_shift_dir=str(shift_dir),
    )
    corpus = _FakeCorpus()
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO", seed=0)
    stack.router._proto_idx = torch.tensor([[1]], dtype=torch.long)

    task_values = set(corpus.task_bytes.values())

    def fake_policy(cfg_, stack_, model_, data, device_, *, timing=None):
        if data == corpus.synth_eval_file_bytes:
            slot = 2
        elif data == corpus.fw_retain_bytes:
            slot = 3
        elif data in task_values:
            slot = 1
        else:
            slot = 0
        stack_.router._proto_idx = torch.tensor(
            [[slot]], dtype=torch.long, device=device_
        )
        return slot

    eval_calls: list[tuple[tuple[str, ...], int]] = []
    eval_ruler_calls: list[tuple[tuple[str, ...], int, int]] = []

    def fake_eval(
        adapter, blobs, *, all_train_bytes, ngram_sample, max_eval_bytes,
        n_slices=3, ruler_version=2,
    ):
        names = tuple(sorted(blobs))
        active = int(stack.router._proto_idx.reshape(-1)[0].item())
        eval_calls.append((names, active))
        eval_ruler_calls.append((names, n_slices, ruler_version))
        if len(names) == 1 and names[0] in corpus.task_bytes:
            task = names[0]
            return {
                "status": "MEASURED",
                "per_domain_bpb": {task: 1.0},
                "per_domain_se_bpb": {task: 0.1},
                "per_domain_nats_per_byte": {task: 0.7},
                "per_domain_se_nats_per_byte": {task: 0.07},
                "n_slices": 1,
                "n_bytes": len(blobs[task]),
                "bounds": {task: None},
            }
        return {
            "status": "MEASURED",
            "bpb": 1.0,
            "se_bpb": 0.1,
            "nats_per_byte": 0.7,
            "se": 0.07,
            "n_slices": 1,
            "n_bytes": sum(len(value) for value in blobs.values()),
        }

    score_state: dict[str, int] = {}

    def fake_score(adapter, cards, queries, *, train_data=None, check_overlap=True):
        score_state["active_slot"] = int(
            stack.router._proto_idx.reshape(-1)[0].item()
        )
        return {"status": "MEASURED", "n_queries": 0}

    monkeypatch.setattr(phase4b, "_proto_eval_policy", fake_policy)
    monkeypatch.setattr(phase4b.phase4a, "_eval_ce_for_set", fake_eval)
    monkeypatch.setattr(phase4b.cl_eval, "score_synth_fact_eval", fake_score)

    point = phase4b.evaluate_stage_moe(
        cfg,
        corpus,
        model,
        stack,
        torch.device("cpu"),
        all_train_bytes=b"all train bytes",
        ngram_sample=b"ngram sample",
        n_slices=16,
        ruler_version=3,
    )

    # Primary probe routing is unchanged (probe-set slot 0).
    assert point["probes_eval"]["routed_expert"] == 0
    assert point["probes_eval_shift"]["routed_expert"] == 0
    # Diagnostics score the same probe blobs through fw_retain's slot 3.
    for name in ("probes_eval_fw_slot", "probes_eval_shift_fw_slot"):
        diagnostic = point[name]
        assert diagnostic["status"] == "MEASURED"
        assert diagnostic["routed_expert"] == 3
        assert diagnostic["routing_policy"] == "fw_retain_slot_diagnostic"
    probe_calls = [
        active for names, active in eval_calls
        if names in (("probe.txt",), ("probe.json",))
    ]
    assert probe_calls.count(0) == 2
    assert probe_calls.count(3) == 2
    assert len(eval_ruler_calls) >= 7
    assert all(n_slices == 16 and version == 3 for _, n_slices, version in eval_ruler_calls)
    assert {names for names, _, _ in eval_ruler_calls} >= {
        ("probe.txt",), ("probe.json",), ("T1",), ("T2",), ("T3",),
    }
    # synth_fact_eval is routed before scoring, logged accurately, then
    # _proto_idx is restored to the pre-synth value (fw_retain slot 3).
    assert point["synth_fact_eval"]["routed_expert"] == 2
    assert score_state["active_slot"] == 2
    assert int(stack.router._proto_idx.reshape(-1)[0].item()) == 3

    # Scoring errors keep the FAILED payload, log the routed slot and still
    # restore _proto_idx.
    stack.router._proto_idx = torch.tensor([[1]], dtype=torch.long)

    def failing_score(adapter, cards, queries, *, train_data=None, check_overlap=True):
        raise RuntimeError("synth scoring failed")

    monkeypatch.setattr(phase4b.cl_eval, "score_synth_fact_eval", failing_score)
    failed = phase4b.evaluate_stage_moe(
        cfg,
        corpus,
        model,
        stack,
        torch.device("cpu"),
        all_train_bytes=b"all train bytes",
        ngram_sample=b"ngram sample",
    )
    assert failed["synth_fact_eval"]["status"] == "FAILED"
    assert failed["synth_fact_eval"]["routed_expert"] == 2
    assert int(stack.router._proto_idx.reshape(-1)[0].item()) == 3


@requires_torch
def test_b3_fixed_spawn_seeds_probation_stores_evidence_and_sleeps():
    import hashlib

    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3_FIXED", seed=0)
    spawner = moe_spawn.SurpriseSpawner(
        moe_spawn.SpawnConfig(
            delta_bpb=0.25, min_consecutive=2, max_experts=4,
            symmetry_noise=0.02, ema_beta=0.5, cooldown_docs=0,
        ),
        stack,
        seed=0,
    )
    torch.manual_seed(3)
    keys = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)
    events = spawner.observe([0.5, 0.5, 2.0, 2.0], stage="T1", step=0, keys=keys)
    assert len(events) == 1
    spawned = events[0].expert_id
    # Centroid seeded from the triggering document and probation opened.
    assert bool(stack.router.proto_filled[spawned])
    assert int(stack.router.proto_probation[spawned]) == 48

    # A document close to the seed is forced onto the clone.
    near = torch.nn.functional.normalize(keys[3] + 0.01 * torch.randn(32), dim=-1)[None]
    assignment = int(stack.proto_assign(near).item())
    assert assignment == spawned
    assert int(stack.router.proto_probation[spawned]) == 47

    # Episodic records carry the true source trust tier (T2 task / T1 aux).
    store = moe_sleep.EpisodicSlotStore()
    for tier in ("T2", "T1"):
        store.add(
            stage="T1", step=0, expert_id=spawned, source="task" if tier == "T2" else "fw_replay",
            loss_bpb=1.0, surprise_bpb=0.3, trust_tier=tier,
            payload_sha256=hashlib.sha256(b"x").hexdigest(),
        )
    assert [r.trust_tier for r in store.records(expert_id=spawned)] == ["T2", "T1"]

    # Clean win promotes.
    consolidator = moe_sleep.SleepConsolidator(
        stack, store, moe_sleep.SleepConfig(min_trust_tier="T2", promote_delta_bpb=0.01)
    )
    report = consolidator.run("T1", lambda e, s: {"delta_bpb": -0.05, "prior_delta_bpb": {}})
    assert report.verdicts[0]["decision"] == "promoted"

    # Prior-task regression rolls back (re-arm the candidate for a new cycle).
    stack.set_expert_metadata(spawned, status="spawned")
    store2 = moe_sleep.EpisodicSlotStore()
    store2.add(
        stage="T1", step=0, expert_id=spawned, source="task", loss_bpb=1.0,
        surprise_bpb=0.3, trust_tier="T2",
        payload_sha256=hashlib.sha256(b"y").hexdigest(),
    )
    consolidator2 = moe_sleep.SleepConsolidator(
        stack, store2, moe_sleep.SleepConfig(min_trust_tier="T2", promote_delta_bpb=0.01)
    )
    report2 = consolidator2.run(
        "T1", lambda e, s: {"delta_bpb": -0.05, "prior_delta_bpb": {"T0": 0.2}}
    )
    assert report2.verdicts[0]["decision"] == "rolled_back"

    # T1-only evidence quarantines (never a silent promote).
    stack.activate_expert(spawned)
    stack.set_expert_metadata(spawned, status="spawned")
    store3 = moe_sleep.EpisodicSlotStore()
    store3.add(
        stage="T1", step=0, expert_id=spawned, source="synth", loss_bpb=1.0,
        surprise_bpb=0.3, trust_tier="T1",
        payload_sha256=hashlib.sha256(b"z").hexdigest(),
    )
    consolidator3 = moe_sleep.SleepConsolidator(
        stack, store3, moe_sleep.SleepConfig(min_trust_tier="T2")
    )
    report3 = consolidator3.run("T1", lambda e, s: {"delta_bpb": -0.05})
    assert report3.verdicts[0]["decision"] == "quarantined"
    assert report3.verdicts[0]["reason"] == "unverified evidence (T1)"


@requires_torch
def test_b0_r64_param_counts_and_task_isolation():
    counts = moe_arms.expected_param_counts("B0_R64")
    assert counts["expert_per_unit"] == 8_355_840       # one r64 expert per task
    assert counts["expert_allocated"] == 33_423_360     # K=4 x r64
    assert counts["router"] == 2_564
    assert counts["trainable_initial"] == 33_425_924

    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B0_R64", seed=0)
    optimizer, report = moe_arms.build_moe_optimizer(stack, "B0_R64")
    assert report["reset_optimizer"] is True
    snapshots = {e: stack.export_expert_state(e) for e in range(4)}
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randint(0, 256, (4, 32), generator=generator)
    targets = torch.randint(0, 256, (4, 32), generator=generator)
    stack.set_step(0)
    stack.set_labels(torch.full((4,), 2, dtype=torch.long))
    loss, _ = phase4b._forward_loss_moe(
        model, inputs.numpy(), targets.numpy(), torch.device("cpu"), False
    )
    (loss + stack.pop_aux_loss()).backward()
    stack.protect_unselected(optimizer, selected={2})
    optimizer.step()
    stack.restore_unselected(optimizer)
    for expert in (0, 1, 3):
        assert _all_bit_equal(stack.export_expert_state(expert), snapshots[expert])
    assert not _all_bit_equal(stack.export_expert_state(2), snapshots[2])


# ---------------------------------------------------------------------------
# 10. Phase 4b v2 fix-pass tests
# ---------------------------------------------------------------------------
@requires_torch
def test_upload_tag_arm_reverse_lookup_is_exact_and_rejects_cross_arm(tmp_path):
    # Exact reverse lookup: every registered arm has one unique tag prefix.
    assert moe_upload._PREFIX_TO_ARM == {
        prefix: arm for arm, prefix in moe_upload._TAG_ARMS.items()
    }
    assert len(moe_upload._PREFIX_TO_ARM) == len(moe_upload._TAG_ARMS)
    for arm, prefix in (
        ("b2_proto", "b2proto"),
        ("b3_fixed", "b3fix"),
        ("b0_r64", "b0r64"),
        ("b2_proto_v2", "b2protov2"),
        ("b3_v2", "b3v2"),
        ("b0_asym", "b0asym"),
    ):
        assert moe_upload._TAG_ARMS[arm] == prefix
        assert moe_upload._PREFIX_TO_ARM[prefix] == arm
    assert moe_upload.expected_phase4b_tag("B2_PROTO_V2", 0) == "phase4b-b2protov2-s0"
    assert moe_upload.expected_phase4b_tag("b3_v2", 3) == "phase4b-b3v2-s3"
    assert moe_upload.expected_phase4b_tag("B0_ASYM", 1) == "phase4b-b0asym-s1"
    assert (
        moe_upload.validate_phase4b_tag("phase4b-b2protov2-s0")
        == "phase4b-b2protov2-s0"
    )
    assert (
        moe_upload.validate_phase4b_tag(
            "phase4b-b3v2-s3", arm="b3_v2", seed=3
        )
        == "phase4b-b3v2-s3"
    )
    for bad_tag, kwargs in [
        # Exact prefixes only: b0 and b0r64 never collapse to each other.
        ("phase4b-b0r64-s0", {"arm": "b0", "seed": 0}),
        ("phase4b-b0-s0", {"arm": "b0_r64", "seed": 0}),
        ("phase4b-b2proto-s0", {"arm": "b2_proto_v2", "seed": 0}),
        ("phase4b-b2protov2-s0", {"arm": "b2_proto", "seed": 0}),
        ("phase4b-b3fix-s0", {"arm": "b3_v2", "seed": 0}),
        ("phase4b-b3v2-s0", {"arm": "b3_fixed", "seed": 0}),
        ("phase4b-b0asym-s0", {"arm": "b0_r64", "seed": 0}),
        ("phase4b-b2v2-s0", {}),  # unknown composite prefix
        ("phase4b-b0r64x-s0", {}),
    ]:
        with pytest.raises(moe_upload.Phase4bUploadGuardError):
            moe_upload.validate_phase4b_tag(bad_tag, **kwargs)

    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO_V2", seed=0)
    path = tmp_path / "v2_package.npz"
    moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "a" * 64},
        lora_config={"rank": 16},
        tag="phase4b-b2protov2-s0", arm="B2_PROTO_V2", seed=0,
    )
    remote = _FakeRemote()
    result = moe_upload.guarded_upload_phase4b(
        remote, path, tag="phase4b-b2protov2-s0",
        arm="b2_proto_v2", seed=0, hub_dir=tmp_path / "hub",
    )
    assert result["uploaded"] is True and result["set_latest_called"] is False
    assert remote.set_latest_calls == 0
    # Package arm vs tag arm mismatch is rejected before any upload.
    before = len(remote.uploads)
    for bad_tag, kwargs in [
        ("phase4b-b3v2-s0", {"arm": "b3_v2", "seed": 0}),
        ("phase4b-b2proto-s0", {}),
        ("phase4b-b0asym-s0", {}),
        ("phase4b-b2protov2-s1", {"arm": "b2_proto_v2", "seed": 1}),
    ]:
        with pytest.raises(moe_upload.Phase4bUploadGuardError):
            moe_upload.guarded_upload_phase4b(
                remote, path, tag=bad_tag, hub_dir=tmp_path / "hub", **kwargs
            )
    assert len(remote.uploads) == before
    assert remote.set_latest_calls == 0


@requires_torch
def test_extract_keys_early_exit_parity_and_cache_hit():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO", seed=0)
    torch.manual_seed(4)
    ids = torch.randint(0, 256, (4, 32), dtype=torch.long)

    keys = stack.extract_keys(model, ids, layer=1)
    assert tuple(keys.shape) == (4, 32)
    parity = stack._early_exit_parity[(id(model), 1, tuple(int(d) for d in ids.shape))]
    assert parity <= 1e-6
    # The early-exit path really stopped before the full 2-layer stack.
    assert stack._early_exit_parity[(id(model), 1, tuple(int(d) for d in ids.shape))] == parity
    stats = stack.key_cache_stats()
    assert stats == {"rows": 4, "hits": 0, "misses": 4, "unique_computed": 4}

    # Repeated batch: every row is a cache hit and keys are identical.
    keys_again = stack.extract_keys(model, ids, layer=1)
    assert torch.equal(keys, keys_again)
    assert stack.key_cache_stats() == {
        "rows": 8, "hits": 4, "misses": 4, "unique_computed": 4,
    }

    # Duplicate rows inside one batch collapse to one cache entry.
    repeated = ids[:1].repeat(3, 1)
    keys_repeated = stack.extract_keys(model, repeated, layer=1)
    assert torch.equal(keys_repeated, keys[:1].repeat(3, 1))
    assert stack.key_cache_stats() == {
        "rows": 11, "hits": 7, "misses": 4, "unique_computed": 4,
    }

    # Mixed batch: one new unique row computed once, cached rows reused.
    mixed = ids.clone()
    mixed[0] = (mixed[0] + 1) % 256
    keys_mixed = stack.extract_keys(model, mixed, layer=1)
    assert torch.equal(keys_mixed[1:], keys[1:])
    assert stack.key_cache_stats() == {
        "rows": 15, "hits": 10, "misses": 5, "unique_computed": 5,
    }
    # Hooks are re-attached after extraction and the model stays trainable.
    assert stack._hooks
    assert stack._attached_model_id == id(model)


@requires_torch
def test_proto_centroids_package_roundtrip_save_load(tmp_path):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO_V2", seed=0)
    basis = torch.eye(32, dtype=torch.float32)[:3]
    keys = torch.stack([basis[0]] * 64 + [basis[1]] * 64 + [basis[2]] * 64)
    sources = ["task"] * 64 + ["fw_replay"] * 64 + ["synth"] * 64
    stack.proto_assign(
        keys, update=True, stage="T1", step=7, source=sources
    )
    report = stack.proto_report()
    assert report["filled_slots"] >= 1
    assert report["claims"][0]["stage"] == "T1"
    assert report["claims"][0]["step"] == 7
    assert report["claims"][0]["source"] in ("task", "fw_replay", "synth")
    assert {c["source"] for c in report["claims"]}.issubset(
        {"task", "fw_replay", "synth"}
    )
    # Force a distinct locked flag and probation count to verify persistence.
    with torch.no_grad():
        stack.router.proto_locked[0] = True
        stack.router.proto_probation[1] = 7
    report = stack.proto_report()
    assert bool(stack.router.proto_locked[0].item()) is True
    assert int(stack.router.proto_probation[1].item()) == 7

    path = tmp_path / "proto_package.npz"
    summary = moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "b" * 64},
        lora_config={"rank": 16, "alpha": 32.0},
        tag="phase4b-b2protov2-s0", arm="B2_PROTO_V2", seed=0,
    )
    proto_summary = summary["proto"]
    # P2-7: centroids are NOT duplicated in the JSON summary; they travel as
    # the moe.router.proto_centroids tensor.
    assert "centroids" not in proto_summary
    assert proto_summary["centroids_in_router_tensor"] is True
    assert proto_summary["counts"] == report["counts"]
    assert proto_summary["filled_mask"] == report["filled_mask"]
    assert proto_summary["locked_mask"] == report["locked_mask"]
    assert proto_summary["lock_flags"] == report["lock_flags"]
    assert proto_summary["claims"] == report["claims"]

    loaded = moe_package.load_adapter_package(path)
    assert "centroids" not in loaded.proto
    assert loaded.proto["counts"] == proto_summary["counts"]
    assert loaded.proto["filled_mask"] == proto_summary["filled_mask"]
    assert loaded.proto["locked_mask"] == proto_summary["locked_mask"]
    assert loaded.proto["lock_flags"] == proto_summary["lock_flags"]
    assert loaded.proto["claims"] == proto_summary["claims"]
    assert np.array_equal(
        loaded.router["router.proto_centroids"],
        stack.router.proto_centroids.detach().cpu().numpy(),
    )
    expected_buffers = {
        "router.proto_centroids": stack.router.proto_centroids,
        "router.proto_counts": stack.router.proto_counts,
        "router.proto_filled": stack.router.proto_filled,
        "router.proto_locked": stack.router.proto_locked,
        "router.proto_probation": stack.router.proto_probation,
    }
    for name, tensor in expected_buffers.items():
        assert np.array_equal(loaded.router[name], tensor.detach().cpu().numpy())

    fresh = moe_arms.build_arm_stack(pretrain.ArmModel(_tiny_cfg(seed=3)), "B2_PROTO_V2", seed=1)
    moe_package.apply_adapter_package(fresh, loaded)
    applied = fresh.proto_report()
    for key in ("centroids", "counts", "filled_mask", "locked_mask", "lock_flags", "claims"):
        assert applied[key] == report[key]
    assert torch.equal(fresh.router.proto_centroids, stack.router.proto_centroids)
    assert torch.equal(fresh.router.proto_counts, stack.router.proto_counts)
    assert torch.equal(fresh.router.proto_filled, stack.router.proto_filled)
    assert torch.equal(fresh.router.proto_locked, stack.router.proto_locked)
    assert torch.equal(fresh.router.proto_probation, stack.router.proto_probation)


@requires_torch
def test_sleep_reevaluates_deferred_t1_candidate_at_t2_and_logs_statuses():
    import hashlib

    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3_FIXED", seed=0)
    stack.activate_expert(1)
    stack.set_expert_metadata(
        1, status="spawned", created_stage="T1", created_step=3, trust_tier="T1"
    )
    stack.set_expert_metadata(2, status="rolled_back")
    stack.set_expert_metadata(3, status="quarantined")

    store = moe_sleep.EpisodicSlotStore()
    store.add(
        stage="T1", step=3, expert_id=1, source="task", loss_bpb=1.0,
        surprise_bpb=0.3, trust_tier="T2",
        payload_sha256=hashlib.sha256(b"t1-evidence").hexdigest(),
    )

    # T1 boundary: the gate byte cap exhausts -> deferred; the expert stays
    # active and is explicitly marked status="deferred" for a later boundary.
    consolidator_t1 = moe_sleep.SleepConsolidator(
        stack, store,
        moe_sleep.SleepConfig(
            min_trust_tier="T2", promote_delta_bpb=0.01, max_gate_bytes=0,
        ),
    )
    report_t1 = consolidator_t1.run(
        "T1", lambda e, s: {"delta_bpb": -0.05, "prior_delta_bpb": {}, "gate_bytes": 10}
    )
    assert [v["expert_id"] for v in report_t1.verdicts] == [1]
    assert report_t1.verdicts[0]["decision"] == "deferred"
    assert "gate byte cap" in report_t1.verdicts[0]["reason"]
    assert report_t1.verdicts[0]["status"] == "deferred"
    assert report_t1.candidate_statuses["1"]["status"] == "deferred"
    assert report_t1.candidate_statuses["1"]["created_stage"] == "T1"
    assert report_t1.status_counts() == {
        "deferred": 1, "rolled_back": 1, "quarantined": 1,
    }
    as_dict = report_t1.to_dict()
    assert as_dict["status_counts"] == report_t1.status_counts()
    assert as_dict["deferred_count"] == 1
    assert as_dict["promoted_count"] == 0
    assert as_dict["quarantined_count"] == 1
    assert "active_count" in as_dict

    # T2 boundary: the deferred T1 candidate is re-evaluated (not filtered
    # out by created_stage) and promotes on fresh T2 evidence.
    store.add(
        stage="T2", step=9, expert_id=1, source="task", loss_bpb=0.9,
        surprise_bpb=0.2, trust_tier="T2",
        payload_sha256=hashlib.sha256(b"t2-evidence").hexdigest(),
    )
    consolidator_t2 = moe_sleep.SleepConsolidator(
        stack, store,
        moe_sleep.SleepConfig(
            min_trust_tier="T2", promote_delta_bpb=0.01, max_gate_bytes=100,
        ),
    )
    seen: list[tuple[int, str]] = []
    report_t2 = consolidator_t2.run(
        "T2",
        lambda e, s: (
            seen.append((e, s)),
            {"delta_bpb": -0.05, "prior_delta_bpb": {}, "gate_bytes": 5},
        )[1],
    )
    assert seen == [(1, "T2")]
    assert report_t2.verdicts[0]["decision"] == "promoted"
    assert report_t2.verdicts[0]["status"] == "promoted"
    assert report_t2.candidate_statuses["1"]["status"] == "promoted"
    assert report_t2.status_counts() == {
        "promoted": 1, "rolled_back": 1, "quarantined": 1,
    }


@requires_torch
def test_b2_proto_v2_sequential_slot_stability():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO_V2", seed=0)
    basis = torch.eye(32, dtype=torch.float32)[:3]
    stage_keys = {
        "T1": basis[0].repeat(64, 1),
        "T2": basis[1].repeat(64, 1),
        "T3": basis[2].repeat(64, 1),
    }
    eval_slots: dict[str, int] = {}
    for index, stage in enumerate(("T1", "T2", "T3")):
        stack.proto_assign(
            stage_keys[stage], update=True, stage=stage, step=index * 64,
            source="task",
        )
        stack.end_proto_stage(stage)
        report = stack.proto_report()
        stage_claims = [c for c in report["claims"] if c["stage"] == stage]
        assert len(stage_claims) == 1, (stage, report["claims"])
        assert stage_claims[0]["source"] == "task"
        assert stage_claims[0]["slot"] == index
        if stage == "T1":
            assert report["filled_slots"] == 1
            assert report["filled_slots"] < 4
            assert len(report["claims"]) == 1
        # Read-only eval pin: identical T1_EVAL slot through T3, no mutation.
        before_centroids = stack.router.proto_centroids.clone()
        before_counts = stack.router.proto_counts.clone()
        eval_slot = int(
            stack.proto_assign(
                basis[0][None], update=False, stage=stage, step=999,
                source="eval",
            ).item()
        )
        assert torch.equal(stack.router.proto_centroids, before_centroids)
        assert torch.equal(stack.router.proto_counts, before_counts)
        if stage == "T1":
            eval_slots["T1_eval"] = eval_slot
        else:
            assert eval_slot == eval_slots["T1_eval"] == 0
        # Task eval pins are distinct slots across stages.
        task_slot = int(
            stack.proto_assign(
                stage_keys[stage][:1].clone(), update=False, stage=stage,
                step=999, source="eval_task",
            ).item()
        )
        eval_slots[stage] = task_slot
    assert eval_slots["T1_eval"] == eval_slots["T1"] == 0
    assert len({eval_slots["T1"], eval_slots["T2"], eval_slots["T3"]}) == 3
    final = stack.proto_report()
    assert final["filled_slots"] == 3
    assert [c["slot"] for c in final["claims"]] == [0, 1, 2]
    assert [c["stage"] for c in final["claims"]] == ["T1", "T2", "T3"]
    assert final["claims"][0]["step"] == 0
    assert final["claims"][1]["step"] == 64
    assert final["claims"][2]["step"] == 128


@requires_torch
def test_b0_asym_exact_param_counts_and_task_isolation():
    counts = moe_arms.expected_param_counts("B0_ASYM")
    r16 = moe_arms.expert_param_count(
        d_model=640, d_ff=1280, n_layers=12, rank=16
    )
    r64 = moe_arms.expert_param_count(
        d_model=640, d_ff=1280, n_layers=12, rank=64
    )
    assert counts["expert_per_unit"] == r16 == 2_088_960
    assert counts["expert_allocated"] == r16 + 3 * r64 == 27_156_480
    assert counts["expert_active_initial"] == 27_156_480
    assert counts["router"] == 2_564
    assert counts["trainable_initial"] == 27_156_480 + 2_564 == 27_159_044
    tiny = moe_arms.expected_param_counts("B0_ASYM", cl_train.TINY_SUBSTRATE)
    tiny_r16 = moe_arms.expert_param_count(
        d_model=32, d_ff=64, n_layers=2, rank=16
    )
    tiny_r64 = moe_arms.expert_param_count(
        d_model=32, d_ff=64, n_layers=2, rank=64
    )
    assert tiny["expert_allocated"] == tiny_r16 + 3 * tiny_r64 == 226_304
    assert tiny["expert_active_initial"] == 226_304
    assert tiny["router"] == 132
    assert tiny["trainable_initial"] == 226_436

    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B0_ASYM", seed=0)
    assert stack.expert_parameter_count() == 226_304
    assert stack.active_expert_parameter_count() == 226_304
    assert stack.router.num_parameters() == 132
    assert stack.config.resolved_ranks == (16, 64, 64, 64)
    assert stack.config.resolved_alphas == (32.0, 128.0, 128.0, 128.0)
    for block in stack.blocks:
        assert block.per_expert_param_counts() == [8704, 34816, 34816, 34816]
    # Mixed ranks really have rank-dependent adapter shapes.
    rank0 = next(iter(stack.export_expert_state(0).values()))
    rank1 = next(iter(stack.export_expert_state(1).values()))
    assert rank0.shape != rank1.shape

    optimizer, report = moe_arms.build_moe_optimizer(stack, "B0_ASYM")
    assert report["reset_optimizer"] is True
    generator = torch.Generator().manual_seed(7)
    inputs = torch.randint(0, 256, (4, 32), generator=generator)
    targets = torch.randint(0, 256, (4, 32), generator=generator)
    stack.set_step(0)
    for expert in range(4):
        stack.set_labels(torch.full((4,), expert, dtype=torch.long))
        loss, _ = phase4b._forward_loss_moe(
            model, inputs.numpy(), targets.numpy(), torch.device("cpu"), False
        )
        assert bool(torch.isfinite(loss).item())

    snapshots = {e: stack.export_expert_state(e) for e in range(4)}
    stack.set_labels(torch.full((4,), 2, dtype=torch.long))
    loss, _ = phase4b._forward_loss_moe(
        model, inputs.numpy(), targets.numpy(), torch.device("cpu"), False
    )
    model.zero_grad(set_to_none=True)
    (loss + stack.pop_aux_loss()).backward()
    stack.protect_unselected(optimizer, selected={2})
    optimizer.step()
    stack.restore_unselected(optimizer)
    for expert in (0, 1, 3):
        assert _all_bit_equal(stack.export_expert_state(expert), snapshots[expert])
    assert not _all_bit_equal(stack.export_expert_state(2), snapshots[2])


# ---------------------------------------------------------------------------
# 13. v2 audit remediation regressions
# ---------------------------------------------------------------------------
@requires_torch
@pytest.mark.parametrize("expert", [0, 1, 3])
def test_merge_serving_b0_asym_mixed_rank_parity(expert):
    model = pretrain.ArmModel(_tiny_cfg(seed=2))
    stack = moe_arms.build_arm_stack(model, "B0_ASYM", seed=0)
    stack.set_label_policy(expert)
    ids = torch.randint(0, 256, (1, 23))
    with torch.no_grad():
        hooked = model(ids)
    base_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.startswith("moe.")
    }
    served = moe_serving.merge_adapter_for_serving(model, expert)
    assert served.scale == stack.blocks[0].logical_scale(expert)
    with torch.no_grad():
        merged = served(ids)
    assert torch.allclose(hooked, merged, atol=1e-4, rtol=1e-4), expert
    for name, param in model.named_parameters():
        if not name.startswith("moe."):
            assert torch.equal(param.detach(), base_before[name]), name


@requires_torch
def test_serving_reload_proto_and_active_mask_preserves_data_ptr():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO_V2", seed=0)
    centroids = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)
    proto_state = {
        "proto_centroids": centroids,
        "proto_counts": torch.tensor([3, 4, 0, 0], dtype=torch.long),
        "proto_filled": torch.tensor([True, True, False, False]),
        "proto_locked": torch.tensor([False, True, False, False]),
        "proto_probation": torch.tensor([0, 7, 0, 0], dtype=torch.long),
    }
    pointers = {
        "centroids": stack.router.proto_centroids.data_ptr(),
        "counts": stack.router.proto_counts.data_ptr(),
        "active_mask": stack.active_mask.data_ptr(),
        "router_active_mask": stack.router.active_mask.data_ptr(),
    }
    report = moe_serving.restore_serving_state(
        stack,
        active_mask=[1.0, 1.0, 0.0, 0.0],
        proto_state=proto_state,
    )
    assert report["proto_restored"] == [
        "proto_centroids", "proto_counts", "proto_filled",
        "proto_locked", "proto_probation",
    ]
    assert stack.router.proto_centroids.data_ptr() == pointers["centroids"]
    assert stack.router.proto_counts.data_ptr() == pointers["counts"]
    assert stack.active_mask.data_ptr() == pointers["active_mask"]
    assert stack.router.active_mask.data_ptr() == pointers["router_active_mask"]
    assert torch.equal(stack.router.proto_centroids, centroids)
    assert stack.active_mask.tolist() == [1.0, 1.0, 0.0, 0.0]
    assert stack.router.active_mask.tolist() == [True, True, False, False]
    # Restoring an omitted expert deactivates it instead of leaving stale state.
    assert stack.expert_metadata(2)["status"] == "inactive"

    # Strict validation: shape / dtype / device mismatches are refused.
    with pytest.raises(ValueError):
        stack.restore_proto_state_({"proto_counts": torch.zeros(3, dtype=torch.long)})
    with pytest.raises(ValueError):
        stack.restore_proto_state_({"proto_counts": torch.zeros(4, dtype=torch.float64)})
    with pytest.raises(ValueError):
        stack.restore_active_mask_([1.0, 1.0, 0.0], deactivate_missing=True)
    with pytest.raises(ValueError):
        stack.restore_active_mask_(
            [0.0, 1.0, 0.0, 0.0], deactivate_missing=True
        )
    # Raw dtype is validated BEFORE any cast: a float64 mask is refused.
    with pytest.raises(ValueError, match="dtype"):
        stack.restore_active_mask_(
            torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
        )
    with pytest.raises(ValueError, match="dtype"):
        stack.restore_active_mask_(
            torch.tensor([1, 1, 0, 0], dtype=torch.int64)
        )


@requires_torch
def test_slot_manager_flush_pin_and_slot_backed_serving_parity():
    model = pretrain.ArmModel(_tiny_cfg(seed=1))
    stack = moe_arms.build_arm_stack(model, "B0", seed=0, slot_count=2)
    # Bring experts 1 and 2 into the two slots.
    for expert in (1, 2):
        stack.set_label_policy(expert)
        with torch.no_grad():
            model(torch.randint(0, 256, (1, 19)))
    slots = stack.slots
    slots.flush()
    assert sorted(slots.assignment) == [1, 2]
    with slots.pinned(1, 2):
        assert slots._pinned == {1, 2}
        with pytest.raises(moe_experts.SlotCapacityError):
            slots.ensure([3])
    # Unpinned, a third expert can evict one of them.
    slots.ensure([3])
    assert 3 in slots.assignment

    # Serving a slot-backed expert reads its PHYSICAL slot and matches the
    # hooked forward, while the resident tensors keep identity.
    stack.set_label_policy(3)
    ids = torch.randint(0, 256, (1, 21))
    with torch.no_grad():
        hooked = model(ids)
    before = {
        name: (id(param), param.data_ptr())
        for name, param in stack.named_parameters()
    }
    served = moe_serving.merge_adapter_for_serving(model, 3)
    assert served.served_slot is not None
    assert slots.slot_of[3].item() == served.served_slot
    with torch.no_grad():
        merged = served(ids)
    assert torch.allclose(hooked, merged, atol=1e-4, rtol=1e-4)
    after = {
        name: (id(param), param.data_ptr())
        for name, param in stack.named_parameters()
    }
    assert before == after


@requires_torch
def test_package_active_mask_restore_and_router_config_mismatch(tmp_path):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3_FIXED", seed=0)
    stack.activate_expert(1)
    stack.set_expert_metadata(1, status="spawned", trust_tier="T2")
    path = tmp_path / "b3.npz"
    moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "a" * 64},
        lora_config={"rank": 16}, tag="phase4b-b3fix-s0", arm="B3_FIXED", seed=0,
    )
    fresh_model = pretrain.ArmModel(_tiny_cfg(seed=4))
    fresh = moe_arms.build_arm_stack(fresh_model, "B3_FIXED", seed=1)
    fresh.activate_expert(2)
    fresh.set_expert_metadata(2, status="active")
    loaded = moe_package.load_adapter_package(path)
    assert loaded.active_mask == [1.0, 1.0, 0.0, 0.0]
    moe_package.apply_adapter_package(fresh, loaded)
    assert fresh.active_mask.tolist() == [1.0, 1.0, 0.0, 0.0]
    assert fresh.router.active_mask.tolist() == [True, True, False, False]
    assert fresh.expert_metadata(2)["status"] == "inactive"

    # A proto package may not be applied to a different proto policy.
    proto_model = pretrain.ArmModel(_tiny_cfg())
    proto = moe_arms.build_arm_stack(proto_model, "B2_PROTO", seed=0)
    proto_path = tmp_path / "proto.npz"
    moe_package.save_adapter_package(
        proto_path, stack=proto,
        base_checkpoint={"tag": "base", "sha256": "b" * 64},
        lora_config={"rank": 16}, tag="phase4b-b2proto-s0", arm="B2_PROTO", seed=0,
    )
    v2_model = pretrain.ArmModel(_tiny_cfg())
    v2 = moe_arms.build_arm_stack(v2_model, "B2_PROTO_V2", seed=0)
    with pytest.raises(moe_package.PackageError, match="router config"):
        moe_package.apply_adapter_package(v2, moe_package.load_adapter_package(proto_path))


@requires_torch
def test_router_buffer_tamper_rejected_by_load_and_upload_guard(tmp_path):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO_V2", seed=0)
    path = tmp_path / "proto.npz"
    moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "c" * 64},
        lora_config={"rank": 16}, tag="phase4b-b2protov2-s0",
        arm="B2_PROTO_V2", seed=0,
    )
    payload = hub.load_checkpoint(path)
    tampered = dict(payload.params)
    centroid_key = "moe.router.proto_centroids"
    tampered[centroid_key] = tampered[centroid_key] + 0.25
    bad_path = tmp_path / "tampered_router.npz"
    hub.save_checkpoint(
        bad_path, params=tampered, optimizer=payload.optimizer,
        rng=np.random.default_rng(0), stream_pos=payload.stream_pos,
        step=payload.step, extra_state=payload.extra_state,
    )
    with pytest.raises(moe_package.PackageCorruptionError, match="router"):
        moe_package.load_adapter_package(bad_path)
    with pytest.raises(moe_upload.Phase4bUploadGuardError, match="router"):
        moe_upload.guard_adapter_package_meta(bad_path)
    remote = _FakeRemote()
    with pytest.raises(moe_upload.Phase4bUploadGuardError, match="router"):
        moe_upload.guarded_upload_phase4b(
            remote, bad_path, tag="phase4b-b2protov2-s0",
            arm="B2_PROTO_V2", seed=0, hub_dir=tmp_path / "hub",
        )
    assert remote.uploads == []


@requires_torch
@pytest.mark.parametrize(
    "arm", ["B2_PROTO", "B3_FIXED", "B0_R64", "B2_PROTO_V2", "B3_V2", "B0_ASYM"]
)
def test_upload_roundtrip_for_all_new_arms(tmp_path, arm):
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, arm, seed=0)
    tag = moe_upload.expected_phase4b_tag(arm, 0)
    path = tmp_path / f"{arm.lower()}.npz"
    moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "d" * 64},
        lora_config={"rank": 16}, tag=tag, arm=arm, seed=0,
    )
    remote = _FakeRemote()
    result = moe_upload.guarded_upload_phase4b(
        remote, path, tag=tag, arm=arm, seed=0, hub_dir=tmp_path / "hub"
    )
    assert result["uploaded"] is True
    assert result["set_latest_called"] is False
    assert result["adapter_only"] is True
    assert remote.set_latest_calls == 0
    assert len(remote.uploads) == 1


@requires_torch
def test_sleep_caps_mark_deferred_and_keep_experts_active(tmp_path):
    import hashlib

    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3_FIXED", seed=0)
    store = moe_sleep.EpisodicSlotStore()
    for expert in (1, 2):
        stack.activate_expert(expert)
        stack.set_expert_metadata(
            expert, parent_expert=0, created_stage="T1", status="spawned",
            trust_tier="T1",
        )
        stack.record_parent_state(expert)
        stack.hotswap_expert_(
            expert, _random_expert_state(stack, expert, seed=expert)
        )
        store.add(
            stage="T1", step=0, expert_id=expert, source="task", loss_bpb=1.0,
            surprise_bpb=0.5, trust_tier="T2",
            payload_sha256=hashlib.sha256(str(expert).encode()).hexdigest(),
        )
    consolidator = moe_sleep.SleepConsolidator(
        stack, store,
        moe_sleep.SleepConfig(
            min_trust_tier="T2", promote_delta_bpb=0.01,
            max_promotions=0, max_rollbacks=0, max_gate_bytes=10_000,
        ),
    )

    def gate(expert, stage):
        if expert == 1:
            return {"delta_bpb": -0.05, "prior_delta_bpb": {}, "gate_bytes": 1}
        return {"delta_bpb": -0.05, "prior_delta_bpb": {"T0": 0.2}, "gate_bytes": 1}

    report = consolidator.run("T1", gate)
    verdicts = {v["expert_id"]: v for v in report.verdicts}
    assert verdicts[1]["decision"] == "deferred"
    assert "promotion cap" in verdicts[1]["reason"]
    assert verdicts[2]["decision"] == "deferred"
    assert "rollback cap" in verdicts[2]["reason"]
    assert stack.expert_metadata(1)["status"] == "deferred"
    assert stack.expert_metadata(2)["status"] == "deferred"
    assert float(stack.active_mask[1]) == 1.0
    assert float(stack.active_mask[2]) == 1.0
    assert report.to_dict()["deferred_count"] == 2
    assert report.to_dict()["active_count"] == stack.active_expert_count()


@requires_torch
def test_extract_keys_keeps_hook_identity_and_bounds_cache():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B2_PROTO", seed=0)
    stack._key_cache_max = 2
    hook_ids = [id(handle) for handle in stack._hooks]
    attached = stack._attached_model_id
    for index in range(4):
        ids = torch.full((1, 32), index, dtype=torch.long)
        stack.extract_keys(model, ids, layer=1)
        assert [id(handle) for handle in stack._hooks] == hook_ids
        assert stack._attached_model_id == attached
        assert stack._adapters_enabled is True
        assert len(stack._key_cache) <= 2


@requires_torch
def test_attach_adapter_moe_keeps_master_weights_fp32():
    model = pretrain.ArmModel(_tiny_cfg())
    config = moe_experts.ExpertConfig(
        n_experts=4, max_experts=4, rank=16, alpha=32.0, routing="proto", seed=0
    )
    stack = moe_experts.attach_adapter_moe(model, config, dtype=torch.float64)
    assert all(p.dtype == torch.float32 for p in stack.parameters())
    assert stack.router.proto_centroids.dtype == torch.float32
    assert stack.active_mask.dtype == torch.float32


@requires_torch
@pytest.mark.parametrize("arm", ["B0", "B2_PROTO_V2", "B3_V2", "B0_ASYM"])
def test_t4_preflight_tiny_model_compiles_every_v2_arm(arm, capsys):
    import phase4b_t4_preflight as preflight

    assert preflight.main(["--tiny-model", "--device", "cpu", "--arm", arm]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["ok"] is True
    assert verdict["compiled_ok"] is True
    assert verdict["graph_breaks"] == 0
    assert verdict["param_contract_ok"] is True


def test_calibration_score_ignores_held_out_eval_and_short_probe_matches_runner():
    import calibrate_phase4b_router as calibration

    result = {
        "t1_not_exhausted": True,
        "t1_validation_stable_through_T3": True,
        "task_dominant_distinct": 3,
        "task_purity_mean": 0.875,
        "slots_filled_after_T1": 2,
        # Held-out eval diagnostics: must never affect the score.
        "t1_eval_stable_through_T3": False,
        "t1_eval_windows_stable_through_T3": False,
        "t1_eval_slot": {"after_T1": 0, "after_T2": 3, "after_T3": 1},
    }
    baseline = calibration._score_policy(result)
    result.update(
        {
            "t1_eval_stable_through_T3": True,
            "t1_eval_windows_stable_through_T3": True,
            "t1_eval_slot": {"after_T1": 2, "after_T2": 2, "after_T3": 2},
        }
    )
    assert calibration._score_policy(result) == baseline

    # Short probes are ONE un-tiled sequence, matching _proto_eval_policy.
    short = calibration._eval_windows(b"abcde", 16)
    assert short.shape == (1, 5)
    assert short[0].tolist() == list(b"abcde")
    long = calibration._eval_windows(bytes(range(32)), 16)
    assert long.shape == (2, 16)
    # Empty probe: no rows (matching _proto_eval_policy's skip).
    assert calibration._eval_windows(b"", 16).shape == (0, 16)


def test_calibration_key_cache_roundtrip_decodes_bytes_digests(tmp_path):
    import calibrate_phase4b_router as calibration

    cache_path = tmp_path / "router_calibration_keys.npz"
    digests = [
        calibration._digest(8, b"window-0"),
        calibration._digest(8, b"window-1"),
    ]
    assert all(isinstance(d, str) and len(d) == 32 for d in digests)
    vectors = {
        digests[0]: np.linspace(0.0, 1.0, 6, dtype=np.float32),
        digests[1]: np.linspace(-1.0, 0.0, 6, dtype=np.float32),
    }

    # _save_key_cache stores digests as S32 bytes; loading must decode them
    # back to the exact hex str keys (never the repr "b'...'").
    calibration._save_key_cache(cache_path, vectors)
    loaded = calibration._load_key_cache(cache_path)
    assert set(loaded) == set(digests)
    assert not any(key.startswith("b'") for key in loaded)
    for digest in digests:
        assert digest in loaded
        assert np.allclose(loaded[digest], vectors[digest])

    # Empty cache round-trips to an empty mapping.
    empty_path = tmp_path / "empty.npz"
    calibration._save_key_cache(empty_path, {})
    assert calibration._load_key_cache(empty_path) == {}

    # Missing file, malformed and length-mismatched caches rebuild to {}.
    assert calibration._load_key_cache(tmp_path / "absent.npz") == {}

    mismatched = tmp_path / "mismatched.npz"
    np.savez(
        mismatched,
        digests=np.asarray(digests, dtype="S32"),
        keys=np.zeros((1, 6), dtype=np.float32),
    )
    assert calibration._load_key_cache(mismatched) == {}

    missing_keys = tmp_path / "missing_keys.npz"
    np.savez(missing_keys, digests=np.asarray(digests, dtype="S32"))
    assert calibration._load_key_cache(missing_keys) == {}

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not an npz payload")
    assert calibration._load_key_cache(corrupt) == {}


class _ReplayCorpus(cl_data.Phase4aCorpus):
    """Phase4aCorpus stand-in whose identity/summary is the recorded frozen one."""

    def file_identity(self):
        return {
            "files": self._summary["files"],
            "manifest_sha256": self._summary["manifest_sha256"],
            "byte_counts": self._summary["byte_counts"],
        }

    def file_identity_sha256(self):
        return hash_payload(self.file_identity())

    def summary(self):
        return self._summary


def _replay_prereg_corpus(replay: dict) -> _ReplayCorpus:
    corpus = object.__new__(_ReplayCorpus)
    corpus._summary = replay["data_summary"]
    corpus.file_info = replay["data_summary"]["files"]
    corpus.manifest_sha256 = replay["data_summary"]["manifest_sha256"]
    corpus.tasks = {
        name: types.SimpleNamespace(
            train_docs=[b""] * replay["domain_split"][name]["train_docs"],
            eval_docs=[b""] * replay["domain_split"][name]["eval_docs"],
        )
        for name in ("T1", "T2", "T3")
    }
    return corpus


def _prereg_config(arm: str, run_config: dict):
    argv = [
        "--arm", arm,
        "--seed", str(run_config["seed"]),
        "--device", run_config["device"],
        "--precision", run_config["precision"],
        "--batch-size", str(run_config["batch_size"]),
        "--grad-accum", str(run_config["grad_accum"]),
        "--steps-per-task", str(run_config["steps_per_task"]),
        "--max-eval-bytes", str(run_config["max_eval_bytes"]),
    ]
    if run_config["compile"]:
        argv.append("--compile")
    parser = phase4b.build_parser()
    return phase4b.config_from_args(parser.parse_args(argv), parser)


def test_param_contract_exposes_adr0027_budget_without_touching_prereg():
    table = moe_arms.assert_param_contract()
    assert table["B0_R64"]["pct_of_core"] == 67.72
    assert table["B0_ASYM"]["pct_of_core"] == 55.02
    assert table["B0_R64"]["diagnostic_over_budget"] is True
    assert table["B0_ASYM"]["diagnostic_over_budget"] is True
    assert table["B0"]["diagnostic_over_budget"] is False
    assert table["B0_R64"]["within_adr0027_15pct"] is False
    # Upper-bound resident basis: allocated + router, not trainable_initial.
    assert table["B3_V2"]["pct_of_core"] == 16.93
    assert table["B3_V2"]["allocated_pct_of_core"] == 16.93
    assert table["B3_V2"]["initial_pct_of_core"] == 4.23
    assert table["B3_V2"]["within_adr0027_15pct"] is False
    assert moe_arms.is_diagnostic_over_budget("B0_ASYM") is True
    assert moe_arms.is_diagnostic_over_budget("B0") is False
    # Budget metadata must never leak into the hashed parameter arithmetic.
    for arm in moe_arms.ALL_ARMS:
        counts = moe_arms.expected_param_counts(arm)
        assert "pct_of_core" not in counts
        assert "diagnostic_over_budget" not in counts

    # Every locked prereg hash is bit-identical across two re-hash runs. The
    # full payloads are gitignored under results/phase4b/ (ADR-0018) and the
    # frozen reference copy is rima-local, so replay the inputs recorded in the
    # tracked manifest instead of reading a host-local checkout. A missing
    # manifest or replay field fails the test; it never skips.
    locked = {
        "B0": ("B0.json", "aa9d7455725434b63586cc1bb04671fb66dd5b3d074974d1a2d7310685f49967"),
        "B1": ("B1.json", "5007ee304efd8931d4e1965252006adad77dbbe64cb3da456f71230e8666877f"),
        "B2": ("B2.json", "40e29201bfd28be38ab81b7a5c53f4859b83c1d33226f95eb341bd116b6bc722"),
        "B3": ("B3.json", "1e4b3ddca050345388cd1d99695d210bb6e1bf46926bbb263e2f77b273c4cc7f"),
        "B0_R64": ("B0_r64.json", "f64aa7f10d9b879d8a02334f87a09fc87707133c6d2483791dbf543e245b9e72"),
        "B2_PROTO": ("B2_proto.json", "8108f29c3c9e27bc4c8af271a81a9fab93491b1713597032cf80432485fc41b5"),
        "B3_FIXED": ("B3_fixed.json", "aeef7fdaddadd91494776739bc8830a62fb50f4774eb6b0d26dfd69cffa45485"),
        "B2_PROTO_V2": ("prereg_B2_proto_v2.json", "2f1560dd3d67641accfa2d536c4a92261e68e23c048d831bdd03cd308ae1a2ed"),
        "B3_V2": ("prereg_B3_v2.json", "eb970d2195b36f66e2e8d60735cc1131242460b069b9793840b525deafe1401a"),
        "B0_ASYM": ("prereg_B0_asym.json", "f5dd3ebfe380e1688afec40f9f6906c6469fae0fba671720efd3cd4032f7af18"),
    }
    manifest_path = REPO_ROOT / "docs" / "notes" / "phase4b-results-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded: dict[str, set[str]] = {}
    for entry in manifest["artifacts"]:
        if "prereg_hash" in entry:
            recorded.setdefault(entry["arm"].upper(), set()).add(entry["prereg_hash"])
    replay = manifest["prereg_replay"]
    corpus = _replay_prereg_corpus(replay)
    for arm, (name, digest) in locked.items():
        # Every tracked artifact for the arm (run result and prereg file) agrees.
        assert recorded.get(arm) == {digest}, f"{arm} ({name})"
        payload = phase4b.prereg_payload(
            _prereg_config(arm, replay["run_config"]), corpus, replay["probes"]
        )
        first = hash_payload(payload)
        assert first == digest, arm
        assert hash_payload(payload) == first, arm  # deterministic re-hash


@requires_torch
def test_sleep_gate_defers_a_cross_stage_candidate():
    model = pretrain.ArmModel(_tiny_cfg())
    stack = moe_arms.build_arm_stack(model, "B3_FIXED", seed=0)
    stack.activate_expert(1)
    stack.set_expert_metadata(1, status="spawned", created_stage="T1")
    cfg = phase4b.Phase4bConfig(
        arm="B3_v2", device="cpu", precision="fp32", data_dir="unused",
        eval_dir="unused", eval_shift_dir="unused",
    )
    gate = phase4b._make_sleep_gate(
        cfg, {}, stage_index=1, previous_label="after_T1", stack=stack
    )
    metrics = gate(1, "T2")
    assert metrics["stage_mismatch"] is True
    assert metrics["candidate_stage"] == "T1"
    assert metrics["gate_stage"] == "T2"


@requires_torch
def test_max_steps_one_skips_zero_step_sleep_consolidation(
    fixture_corpus, fixture_probes, tmp_path, capsys
):
    eval_dir, shift_dir = fixture_probes
    out = tmp_path / "b3_v2.json"
    argv = [
        "--arm", "B3_v2", "--smoke-steps", "1", "--max-steps", "1",
        "--data-dir", str(fixture_corpus),
        "--eval-dir", str(eval_dir), "--eval-shift-dir", str(shift_dir),
        "--run-dir", str(tmp_path / "run"), "--out", str(out),
    ]
    assert phase4b.main(argv) == 0
    artifact = json.loads(out.read_text(encoding="utf-8"))
    # T1 ran (one step); T2/T3 are 0-step stages and must not run the
    # consolidator on a delta_bpb of exactly 0.0.
    assert list(artifact["moe"]["sleep"]) == ["T1"]


@requires_torch
def test_package_slot_mapping_roundtrip(tmp_path):
    model = pretrain.ArmModel(_tiny_cfg(seed=1))
    stack = moe_arms.build_arm_stack(model, "B2", seed=0, slot_count=2)
    for expert in (1, 3):
        stack.set_label_policy(expert)
        with torch.no_grad():
            model(torch.randint(0, 256, (1, 17)))
    stack.slots.flush()
    mapping = stack.slots.snapshot_mapping()
    path = tmp_path / "slot_package.npz"
    moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "e" * 64},
        lora_config={"rank": 16}, tag="phase4b-b2-s0", arm="B2", seed=0,
    )
    loaded = moe_package.load_adapter_package(path)
    assert loaded.slot_state["slots"] == 2
    assert loaded.slot_state["assignment"] == mapping["assignment"]
    assert loaded.slot_state["slot_of"] == mapping["slot_of"]

    fresh_model = pretrain.ArmModel(_tiny_cfg(seed=2))
    fresh = moe_arms.build_arm_stack(fresh_model, "B2", seed=1, slot_count=2)
    pointer = fresh.slots.slot_of.data_ptr()
    moe_package.apply_adapter_package(fresh, loaded)
    assert fresh.slots.assignment == mapping["assignment"]
    assert fresh.slots.slot_of.tolist() == mapping["slot_of"]
    assert fresh.slots.slot_of.data_ptr() == pointer
    for slot, expert in enumerate(mapping["assignment"]):
        if expert is not None:
            assert fresh.slots.assignment[slot] == expert


@requires_torch
def test_package_slot_state_drops_inactive_occupant(tmp_path):
    model = pretrain.ArmModel(_tiny_cfg(seed=1))
    stack = moe_arms.build_arm_stack(model, "B0", seed=0, slot_count=2)
    stack.set_label_policy(1)
    with torch.no_grad():
        model(torch.randint(0, 256, (1, 17)))
    stack.slots.flush()
    assert stack.slots.assignment[0] == 1
    stack.deactivate_expert(1)
    path = tmp_path / "inactive_slot.npz"
    moe_package.save_adapter_package(
        path, stack=stack,
        base_checkpoint={"tag": "base", "sha256": "f" * 64},
        lora_config={"rank": 16}, tag="phase4b-b0-s0", arm="B0", seed=0,
    )
    loaded = moe_package.load_adapter_package(path)
    assert 1 not in loaded.expert_ids()
    assert loaded.slot_state["assignment"][0] is None
    assert loaded.slot_state["slot_of"][1] == -1

    fresh_model = pretrain.ArmModel(_tiny_cfg(seed=2))
    fresh = moe_arms.build_arm_stack(fresh_model, "B0", seed=1, slot_count=2)
    moe_package.apply_adapter_package(fresh, loaded)
    assert fresh.slots.assignment[0] is None
    assert fresh.slots.slot_of[1].item() == -1
    assert 1 not in fresh.slots.assignment


@requires_torch
def test_package_router_mode_mismatch_rejected_for_non_proto_arms(tmp_path):
    b0_model = pretrain.ArmModel(_tiny_cfg())
    b0 = moe_arms.build_arm_stack(b0_model, "B0", seed=0)
    path = tmp_path / "b0.npz"
    moe_package.save_adapter_package(
        path, stack=b0,
        base_checkpoint={"tag": "base", "sha256": "a" * 64},
        lora_config={"rank": 16}, tag="phase4b-b0-s0", arm="B0", seed=0,
    )
    loaded = moe_package.load_adapter_package(path)
    assert loaded.router_config["mode"] == "oracle"
    b2_model = pretrain.ArmModel(_tiny_cfg())
    b2 = moe_arms.build_arm_stack(b2_model, "B2", seed=0)
    with pytest.raises(moe_package.PackageError, match="router config"):
        moe_package.apply_adapter_package(b2, loaded)


@requires_torch
def test_non_resident_slot_serving_parity():
    model = pretrain.ArmModel(_tiny_cfg(seed=1))
    stack = moe_arms.build_arm_stack(model, "B0", seed=0, slot_count=2)
    for expert in (1, 2):
        stack.set_label_policy(expert)
        with torch.no_grad():
            model(torch.randint(0, 256, (1, 19)))
    slots = stack.slots
    assert slots.slot_of[3].item() == -1  # expert 3 is NOT resident yet
    stack.set_label_policy(3)
    ids = torch.randint(0, 256, (1, 21))
    with torch.no_grad():
        hooked = model(ids)
    served = moe_serving.merge_adapter_for_serving(model, 3)
    assert served.served_slot >= 0
    assert slots.assignment[served.served_slot] == 3
    with torch.no_grad():
        merged = served(ids)
    assert torch.allclose(hooked, merged, atol=1e-4, rtol=1e-4)


@requires_torch
def test_mixed_rank_rejects_slot_count_below_k():
    model = pretrain.ArmModel(_tiny_cfg())
    with pytest.raises(ValueError, match="mixed-rank"):
        moe_arms.build_arm_stack(model, "B0_ASYM", seed=0, slot_count=2)
