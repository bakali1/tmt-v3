"""Pre-launch assertions for wip/p5-o1-reserve-het (Phase A)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import run_phase35_upcycle as p35  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.eval import ce_ruler  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402


def _fake_corpus(n_train: int = 4096):
    rng = np.random.default_rng(7)
    tasks = {}
    for idx, name in enumerate(("T1", "T2", "T3")):
        tag = bytes([ord("A") + idx]) * 16
        train_b = (tag + bytes(rng.integers(32, 126, size=n_train, dtype=np.uint8))).ljust(n_train, b"x")[:n_train]
        eval_b = bytes(rng.integers(32, 126, size=n_train, dtype=np.uint8))
        tasks[name] = SimpleNamespace(
            name=name,
            train_bytes=train_b,
            eval_bytes=eval_b,
        )
    return SimpleNamespace(
        tasks=tasks,
        fw_replay_bytes=b"FW" * (n_train // 2),
        fw_retain_bytes=b"FR" * (n_train // 2),
        synth_train_stream=b"SY" * (n_train // 2),
    )


def test_hf_upload_prefix_allowlist_includes_phase5_o1():
    assert p35._validate_hf_upload_target(
        "bakali1/p4b-verify-scratch", "adr0006_gap_to_joint/test_arm/"
    ) == ("bakali1/p4b-verify-scratch", "adr0006_gap_to_joint/test_arm")
    assert p35._validate_hf_upload_target(
        "bakali1/p4b-verify-scratch", "phase5_o1_reserve_het/CL_rsv_s2/"
    ) == ("bakali1/p4b-verify-scratch", "phase5_o1_reserve_het/CL_rsv_s2")
    with pytest.raises(ValueError, match="forbidden repo"):
        p35._validate_hf_upload_target(
            "bakali1/tmt3-check-points", "phase5_o1_reserve_het/CL_rsv_s2/"
        )
    with pytest.raises(ValueError, match=r"\.\."):
        p35._validate_hf_upload_target(
            "bakali1/p4b-verify-scratch", "phase5_o1_reserve_het/../escape"
        )
    with pytest.raises(ValueError, match="must start with"):
        p35._validate_hf_upload_target(
            "bakali1/p4b-verify-scratch", "other_prefix/CL_rsv_s2/"
        )


def test_task_order_parsing_and_stage_stream_permutation():
    assert p35._parse_task_order(None) == ("T1", "T2", "T3")
    assert p35._parse_task_order("T3,T2,T1") == ("T3", "T2", "T1")
    assert p35._parse_task_order(" t2 , t1 , t3 ") == ("T2", "T1", "T3")
    for bad in ("T1,T2", "T1,T1,T3", "T1,T2,T4"):
        with pytest.raises(ValueError, match="permutation"):
            p35._parse_task_order(bad)

    corpus = _fake_corpus()
    s0 = cl_data.StageStream(
        corpus, stage_index=0, steps=2, batch_size=2, grad_accum=1,
        seq_len=32, seed=0, task_order=("T3", "T2", "T1"),
    )
    assert s0.sources["task"] == corpus.tasks["T3"].train_bytes
    assert s0.sources["prior"] == b""
    s1 = cl_data.StageStream(
        corpus, stage_index=1, steps=2, batch_size=2, grad_accum=1,
        seq_len=32, seed=0, task_order=("T3", "T2", "T1"),
    )
    assert s1.sources["task"] == corpus.tasks["T2"].train_bytes
    assert s1.sources["prior"] == corpus.tasks["T3"].train_bytes
    s2 = cl_data.StageStream(
        corpus, stage_index=2, steps=2, batch_size=2, grad_accum=1,
        seq_len=32, seed=0, task_order=("T3", "T2", "T1"),
    )
    assert s2.sources["task"] == corpus.tasks["T1"].train_bytes
    assert corpus.tasks["T3"].train_bytes in s2.sources["prior"]
    assert corpus.tasks["T2"].train_bytes in s2.sources["prior"]


def test_compute_derived_metrics_reverse_order():
    def pt(t1, t2, t3, fw):
        return {
            "T1_eval": {"status": "MEASURED", "bpb": t1},
            "T2_eval": {"status": "MEASURED", "bpb": t2},
            "T3_eval": {"status": "MEASURED", "bpb": t3},
            "fw_retain_eval": {"status": "MEASURED", "bpb": fw},
            "probes_eval": {"status": "MEASURED", "bpb": 2.0},
            "probes_eval_shift": {"status": "MEASURED", "bpb": 2.1},
        }

    eval_points = {
        "T0": pt(1.50, 1.60, 1.70, 1.30),
        "after_T3": pt(1.50, 1.60, 1.40, 1.31),
        "after_T2": pt(1.50, 1.35, 1.42, 1.32),
        "after_T1": pt(1.25, 1.38, 1.46, 1.33),
    }
    derived = cl_eval.compute_derived_metrics(eval_points, task_order=("T3", "T2", "T1"))
    assert derived["task_order"] == ["T3", "T2", "T1"]
    assert derived["final_stage"] == "after_T1"
    assert derived["ACQUIRE"]["T3"] == pytest.approx(-0.30)
    assert derived["ACQUIRE"]["T2"] == pytest.approx(-0.25)
    assert derived["ACQUIRE"]["T1"] == pytest.approx(-0.25)
    assert derived["RETAIN"]["T3"] == pytest.approx(0.06)
    assert derived["RETAIN"]["T2"] == pytest.approx(0.03)
    assert derived["RETAIN"]["T1"] == pytest.approx(0.00)
    assert derived["BWT"] == pytest.approx((0.06 + 0.03 + 0.00) / 3.0)
    assert derived["NO_REGRESSION"]["fw_retain_eval"]["bpb_after_T1"] == pytest.approx(1.33)
    assert derived["NO_REGRESSION"]["fw_retain_eval"]["delta_bpb"] == pytest.approx(0.03)


def test_max_eval_bytes_disjoint_minimum():
    need = ce_ruler.min_disjoint_bytes(3, 20_000)
    # Charter requires max_eval_bytes >= 80_003 (e.g., 128_000) so 3x20k B disjoint never fails.
    assert need <= 80_003
    assert 128_000 >= need
    assert p35.build_parser().get_default("max_eval_bytes") >= 80_003


def test_v3_rejects_insufficient_task_eval_domain_before_training():
    class Corpus:
        def task_eval_bytes(self, task):
            return b"x" * (ce_ruler.min_disjoint_bytes(16, 20_000) - (task == "T2"))

    with pytest.raises(ValueError, match="T2_eval.*needs at least 340,016 bytes"):
        p35._validate_v3_task_eval_bytes(Corpus(), 16)


def test_eval_max_bytes_is_written_to_ruler_output(monkeypatch):
    def fake_evaluate_ce(*args, **kwargs):
        return ce_ruler.CEResult(
            nats_per_byte=0.5,
            se=0.1,
            per_domain={"demo": 0.5},
            per_domain_se={"demo": 0.1},
            n_slices=1,
            n_bytes=4,
        )

    monkeypatch.setattr(ce_ruler, "evaluate_ce", fake_evaluate_ce)
    result = cl_eval.evaluate_ce_sets(
        object(), {"demo": b"x" * 80_003}, n_slices=3, slice_bytes=20_000,
        max_eval_bytes=80_003,
    )

    assert result["eval_max_bytes"] == 80_003
    assert result["row"]["eval_max_bytes"] == 80_003


def test_het_r32_param_budget_alpha_scaling_and_t1_to_s0_routing():
    torch = pytest.importorskip("torch")
    sub = cl_train.BASE_SUBSTRATE
    ranks = (32, 16, 16, 16)
    base_rank, base_alpha = 16, 32.0
    alphas = tuple((base_alpha / base_rank) * float(r) for r in ranks)
    assert alphas == (64.0, 32.0, 32.0, 32.0)

    upper_layers = int(sub["n_layers"]) - 6
    total_params = sum(
        p35._per_expert_params(
            d_model=int(sub["d_model"]),
            d_ff=int(sub["d_ff"]),
            upper_layers=upper_layers,
            rank=r,
        )
        for r in ranks
    )
    assert total_params == 5_222_400
    assert total_params / float(p35.CORE_V1_PARAMS) == pytest.approx(0.1057968, rel=1e-4)
    assert total_params <= p35.ADR0027_CAP * p35.CORE_V1_PARAMS

    # Verify tiny model with reserve_replay_slot=1 & expert_ranks=(32,16,16,16)
    # maps fw_replay/synth -> slot 1, T1 -> slot 0, and leaves slot 1 unlocked at end_stage.
    tiny = cl_train.TINY_SUBSTRATE
    pcfg = cl_train.build_pretrain_config(
        substrate=tiny, seq_len=int(tiny["seq_len"]), batch_size=2,
        precision="fp32", seed=0, out_dir="/tmp/p5_o1_unit",
    )
    model = cl_train.build_model(pcfg, device=torch.device("cpu"))
    cfg = moe_experts.ExpertConfig(
        n_experts=4,
        max_experts=4,
        rank=16,
        alpha=32.0,
        expert_ranks=ranks,
        expert_alphas=alphas,
        top_k=1,
        routing="proto",
        split_layer=1,
        proto_layer=1,
        sim_threshold=0.20,
        claim_block=4,
        claim_block_mode="consecutive",
        lock_at_stage_end=True,
        reserve_replay_slot=1,
        replay_sources=("fw_replay", "synth"),
    )
    stack = moe_experts.attach_adapter_moe(model, cfg)
    assert tuple(cfg.resolved_ranks) == (32, 16, 16, 16)
    assert tuple(cfg.resolved_alphas) == (64.0, 32.0, 32.0, 32.0)

    d = int(tiny["d_model"])
    gen = torch.Generator().manual_seed(42)
    k_fw = torch.randn(2, d, generator=gen)
    k_t1 = torch.randn(2, d, generator=gen)

    idx_fw = stack.proto_assign(k_fw, update=True, stage="T1", step=0, source=["fw_replay", "synth"])
    assert idx_fw.view(-1).tolist() == [1, 1]
    assert bool(stack.router.proto_filled[1].item()) is True
    assert bool(stack.router.proto_filled[0].item()) is False

    idx_t1 = stack.proto_assign(k_t1, update=True, stage="T1", step=1, source=["task", "task"])
    assert idx_t1.view(-1).tolist() == [0, 0]
    assert bool(stack.router.proto_filled[0].item()) is True

    stack.end_proto_stage("T1")
    assert bool(stack.router.proto_locked[0].item()) is True
    assert bool(stack.router.proto_locked[1].item()) is False

    # Verify _prereg_dict accepts --task-order and rejects combo with --order-free-joint
    ns = SimpleNamespace(
        tiny_model=True, base_checkpoint=None, split_layer=1, k_pre=4, rank=16, alpha=32.0,
        cosine_scale=16.0, aux_loss_free=False, aux_alpha=0.0, bias_update_rate=1e-3,
        adapter_dropout=0.0, base_lr=1e-4, adapter_lr=1e-3, weight_decay=0.01, grad_clip=1.0,
        batch_size=2, grad_accum=1, steps=2, steps_per_task=2, sim_threshold=0.20,
        precision="fp32", compile=False, seed=0, cl_arm="B2_PROTO", centered_l6_proto=False,
        freeze_locked_slots=True, exclude_replay_slots_from_freeze=True,
        reserve_replay_slot=True, replay_slot=1, expert_ranks="32,16,16,16",
        allow_diag_over_cap=False, order_free_joint=False, task_order="T3,T2,T1",
    )
    prereg = p35._prereg_dict(ns, mode="cl_eval:B2_PROTO")
    assert prereg["task_order"] == ["T3", "T2", "T1"]
    assert prereg["expert_ranks"] == [32, 16, 16, 16]
    assert prereg["reserve_replay_slot"] is True


def test_oracle_rejects_permuted_replay_labels():
    args = p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B0", "--task-order", "T3,T2,T1",
    ])
    with pytest.raises(ValueError, match="oracle replay"):
        p35.run_cl_eval(args)


def test_driver_timeout_while_stdout_open(tmp_path):
    import signal
    import p5_o1_driver as driver

    path = tmp_path / "output.log"
    rc, out = driver.run_cmd(
        [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(5)"],
        timeout=1, log_path=path,
    )
    assert rc == -signal.SIGKILL
    assert out == path.read_text() == "ready\n"
    assert driver.ACTIVE_PROC[0] is None


def test_v3_preflight_checks_retention_and_each_nested_probe(tmp_path):
    n = ce_ruler.min_disjoint_bytes(16, 20_000)
    data = b"x" * n
    corpus = SimpleNamespace(task_eval_bytes=lambda _: data, fw_retain_bytes=data[:-1])
    with pytest.raises(ValueError, match="fw_retain_eval"):
        p35._validate_v3_task_eval_bytes(corpus, 16)
    corpus.fw_retain_bytes = data
    paths = [("probes_eval", tmp_path / "missing"), ("probes_eval_shift", tmp_path / "shift")]
    nested = tmp_path / "shift" / "nested"
    nested.mkdir(parents=True)
    (nested / "a").write_bytes(data)
    (nested / "b").write_bytes(data[:-1])
    with pytest.raises(ValueError, match="probes_eval_shift/nested/b"):
        p35._validate_v3_task_eval_bytes(corpus, 16, paths)
    (nested / "b").write_bytes(data)
    assert p35._validate_v3_task_eval_bytes(corpus, 16, paths) == n


def test_v2_cli_rejects_large_slice_count_without_opt_in():
    with pytest.raises(ValueError, match="requires --ce-ruler-version 3"):
        p35.main(["--mode", "cl_eval", "--ce-slices", "16"])
