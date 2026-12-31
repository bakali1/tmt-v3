"""CPU-only Phase 5 preregistration and guard checks."""

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tmt3.cl import t0_cache, train
from tmt3.cl.phase5_prep import CANDIDATES, EXCLUDED, Phase5Prereg
from tmt3.eval import ce_ruler as ce
from tmt3.moe import experts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_phase35_upcycle as p35  # noqa: E402


@pytest.mark.parametrize("tasks", [5, 6, 7])
def test_allocated_budget_includes_replay_and_spares(tasks):
    prereg = Phase5Prereg(tasks, 16)
    assert (prereg.n_experts, prereg.rank, prereg.alpha, prereg.replay_slot) == (8, 12, 24.0, 1)
    sub = train.BASE_SUBSTRATE
    budget = p35.compute_param_accounting(
        d_model=sub["d_model"], d_ff=sub["d_ff"], n_layers=sub["n_layers"],
        split_layer=6, rank=prereg.rank, k_pre=0, k_cl_active=tasks + 1,
        k_total_slots=prereg.n_experts, use_shared_expert=False,
    )
    assert budget["per_expert"] == 783_360
    assert budget["cl_active_routed_params"] == (tasks + 1) * 783_360
    assert budget["cl_allocated_routed_params"] == 6_266_880
    assert budget["core_params"] == 49_362_560
    assert budget["cl_allocated_pct_of_core"] == 12.70
    assert budget["adr0027_compliant"]


def test_ledger_allowlist():
    assert EXCLUDED == {"I-07", "I-08", "I-08v2"}
    assert CANDIDATES == {"I-21+I-16", "I-18"}
    for arm in EXCLUDED | {"unknown"}:
        with pytest.raises(ValueError, match="candidate"):
            Phase5Prereg(7, 32, arm)
    for arm in CANDIDATES:
        assert Phase5Prereg(7, 32, arm).candidate == arm


@pytest.mark.parametrize("tasks,slices", [(4, 16), (8, 32), (5, 15), (7, 33), (5.0, 16)])
def test_invalid_design(tasks, slices):
    with pytest.raises(ValueError):
        Phase5Prereg(tasks, slices)


@pytest.mark.parametrize("tasks", [5, 6, 7])
def test_sequential_slots(tmp_path, tasks):
    torch = pytest.importorskip("torch")
    prereg = Phase5Prereg(tasks, 32)
    tiny = train.TINY_SUBSTRATE
    cfg = train.build_pretrain_config(
        substrate=tiny, seq_len=tiny["seq_len"], batch_size=2,
        precision="fp32", seed=0, out_dir=str(tmp_path),
    )
    model = train.build_model(cfg, device=torch.device("cpu"))
    stack = experts.attach_adapter_moe(model, experts.ExpertConfig(
        n_experts=prereg.n_experts, rank=prereg.rank, alpha=prereg.alpha,
        routing="proto", split_layer=1, proto_layer=1, lock_at_stage_end=True,
        reserve_replay_slot=prereg.replay_slot,
    ))
    params = stack.expert_parameters()
    optimizer = torch.optim.AdamW(params, lr=0.01)
    keys = torch.eye(9, tiny["d_model"])  # replay, then orthogonal task probes
    initial = p35._snapshot_frozen_slots(stack, set(range(8)))
    frozen = {}
    expected = [0, 2, 3, 4, 5, 6, 7]

    def step(selected):
        # Dense gradients stress locked and unselected rows, including AdamW decay.
        for param in params:
            param.grad = torch.ones_like(param)
        stepped, _ = p35._apply_freeze_step_guard(
            stack, optimizer, params, selected_union=selected,
            frozen_slots=set(frozen), grad_clip=1.0,
        )
        assert stepped

    for task in range(1, tasks + 1):
        stage = f"T{task}"
        slot = prereg.slot_for_task(task)
        assert slot == expected[task - 1]
        routed = stack.proto_assign(
            keys[[0, 0, task]], stage=stage, source=["fw_replay", "synth", "task"],
        ).flatten().tolist()
        assert routed == [1, 1, slot]
        step(set(routed) | set(frozen))
        assert not p35._verify_frozen_slots_unchanged(stack, {slot: initial[slot]})["all_bit_equal"]
        stack.end_proto_stage(stage)
        frozen.update(p35._snapshot_frozen_slots(stack, {slot}))
        assert stack.router.proto_locked.nonzero().flatten().tolist() == expected[:task]
        assert stack.router.proto_filled.nonzero().flatten().tolist() == list(range(task + 1))
        # Exercise even the last lock with another replay update.
        step({1} | set(frozen))
        check = p35._verify_frozen_slots_unchanged(stack, frozen)
        assert check["all_bit_equal"] and check["max_abs_diff"] == 0.0
        probes = stack.proto_assign(keys[1:task + 1], update=False)
        assert probes.flatten().tolist() == expected[:task]
        for unused in expected[task:]:
            state = stack.export_expert_state(unused)
            assert all(torch.equal(t, initial[unused][k]) for k, t in state.items())
            b = [t for k, t in state.items() if k.endswith("_B")]
            assert b and all(torch.count_nonzero(t) == 0 for t in b)
            assert torch.count_nonzero(stack.router.proto_centroids[unused]) == 0

    before = p35._snapshot_frozen_slots(stack, set(range(8)))
    bank = copy.deepcopy(stack.router.state_dict())
    with pytest.raises(ValueError, match="capacity"):
        prereg.slot_for_task(tasks + 1)
    assert p35._verify_frozen_slots_unchanged(stack, before)["all_bit_equal"]
    assert all(torch.equal(t, bank[k]) for k, t in stack.router.state_dict().items())


@pytest.mark.parametrize("count", [16, 32])
@pytest.mark.parametrize("offset,limit", [(0, 128), (1024, 512)])
def test_v3_overlap_thresholds(count, offset, limit):
    rng = np.random.default_rng(82)
    slices = [ce.CESlice(domain="d", data=rng.bytes(20_001)) for _ in range(count)]
    last = slices[-1].data

    def training_bytes(length):
        # Different neighbors ensure the injected match is exactly length bytes.
        end = offset + length
        return (bytes([last[offset - 1] ^ 1]) + last[offset:end]
                + bytes([last[end] ^ 1]))

    ce._overlap_guard(slices, training_bytes(limit - 1), slice_mode="disjoint")
    with pytest.raises(ce.OverlapError, match="partial byte overlap"):
        ce.evaluate_ce(None, slices, ruler_version=3, n_slices=count,
                       train_data=training_bytes(limit))


@pytest.mark.parametrize("count", [16, 32])
def test_v3_per_slice_digest(count):
    torch = pytest.importorskip("torch")
    prereg = Phase5Prereg(7, count)
    rng = np.random.default_rng(75)
    raw = rng.bytes(ce.min_disjoint_bytes(count, ce.DEFAULT_SLICE_BYTES))
    train_bytes = rng.bytes(4096)
    model = SimpleNamespace(logprobs=lambda data: np.full((len(data), 256), -math.log(256)))
    ce._clear_ngram_cache()
    result = ce.evaluate_ce(
        model, {"d": raw}, n_slices=prereg.n_slices, ruler_version=prereg.ruler_version,
        slice_mode=prereg.slice_mode, train_data=train_bytes,
    )
    assert (result.ruler_version, result.n_slices, result.n_bytes) == (3, count, count * 20_000)
    point = {name: {"status": "MEASURED"} for name in (
        "T1_eval", "T2_eval", "T3_eval", "fw_retain_eval", "probes_eval",
        "probes_eval_shift", "synth_fact_eval",
    )}
    point["fw_retain_eval"]["ngram_baseline_bpb"] = {"d": result.ngram_baseline["d"] / math.log(2)}
    stack = SimpleNamespace(
        _key_cache={}, key_cache_stats=lambda: {}, router=SimpleNamespace(is_proto=False),
        set_label_policy=lambda _: None,
    )
    snap = t0_cache._snapshot(point, stack, ngram=train_bytes, code_hash_value="test")

    def restored(snapshot):
        ce._clear_ngram_cache()
        t0_cache._restore(snapshot, stack, model, torch, torch.device("cpu"),
                          ngram=train_bytes, code_hash_value="test")
        return len(ce._IMPORTED_NGRAM_HASH_CACHE)

    assert restored(snap) == count
    missing = copy.deepcopy(snap)
    del missing["ngram_cache"]["per_slice_nll_sha256"]
    assert restored(missing) == 0
    wrong = copy.deepcopy(snap)
    wrong["ngram_cache"]["per_slice_nll_sha256"] = "0" * 64
    assert restored(wrong) == 0
    first, *_, last = snap["ngram_cache"]["entries"]
    assert first["nll"] != last["nll"]
    first["nll"], last["nll"] = last["nll"], first["nll"]
    assert restored(snap) == 0
