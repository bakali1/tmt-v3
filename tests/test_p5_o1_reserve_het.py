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


def test_b2_proto_n_experts_validation_and_prereg_parity():
    base_kwargs = dict(
        tiny_model=True, base_checkpoint=None, split_layer=1, k_pre=4, rank=16, alpha=32.0,
        cosine_scale=16.0, aux_loss_free=False, aux_alpha=0.0, bias_update_rate=1e-3,
        adapter_dropout=0.0, base_lr=1e-4, adapter_lr=1e-3, weight_decay=0.01, grad_clip=1.0,
        batch_size=2, grad_accum=1, steps=2, steps_per_task=2, sim_threshold=0.20,
        precision="fp32", compile=False, seed=0, cl_arm="B2_PROTO", centered_l6_proto=False,
        freeze_locked_slots=True, exclude_replay_slots_from_freeze=True,
        reserve_replay_slot=True, replay_slot=1, expert_ranks=None,
        allow_diag_over_cap=False, order_free_joint=False, task_order=None,
    )
    prereg_default = p35._prereg_dict(SimpleNamespace(**base_kwargs), mode="cl_eval:B2_PROTO")
    prereg_four = p35._prereg_dict(
        SimpleNamespace(**base_kwargs, n_experts=4), mode="cl_eval:B2_PROTO"
    )
    prereg_eight = p35._prereg_dict(
        SimpleNamespace(**base_kwargs, n_experts=8), mode="cl_eval:B2_PROTO"
    )
    assert "n_experts" not in prereg_default
    assert "n_experts" not in prereg_four
    assert prereg_default == prereg_four
    assert prereg_eight["n_experts"] == 8
    assert p35.hash_payload(prereg_default) == p35.hash_payload(prereg_four)
    assert p35.hash_payload(prereg_eight) != p35.hash_payload(prereg_default)

    for bad_arm in ("B0", "JOINT", "B2_COSINE_PROTO"):
        args = p35.build_parser().parse_args([
            "--mode", "cl_eval", "--cl-arm", bad_arm, "--n-experts", "8",
        ])
        with pytest.raises(ValueError, match="only supported with --cl-arm B2_PROTO"):
            p35.run_cl_eval(args)
    for bad_n in ("0", "-2"):
        args = p35.build_parser().parse_args([
            "--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--n-experts", bad_n,
        ])
        with pytest.raises(ValueError, match="positive int"):
            p35.run_cl_eval(args)
    for bad_prog in (True, np.bool_(True), 4.7):
        with pytest.raises(ValueError, match="positive int"):
            p35._prereg_dict(SimpleNamespace(**base_kwargs, n_experts=bad_prog), mode="cl_eval:B2_PROTO")
    # Invalid B2_PROTO geometry must fail BEFORE preregistration / --dry-run.
    for argv, pattern in (
        (["--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--n-experts", "1", "--reserve-replay-slot", "--dry-run"], "requires --n-experts >= 2"),
        (["--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--n-experts", "8", "--reserve-replay-slot", "--replay-slot", "8", "--dry-run"], "out of range for n_experts=8"),
        (["--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--n-experts", "8", "--expert-ranks", "16,16,16,16", "--dry-run"], "expected 8 for --cl-arm B2_PROTO"),
    ):
        args = p35.build_parser().parse_args(argv)
        with pytest.raises(ValueError, match=pattern):
            p35.run_cl_eval(args)
    args_up = p35.build_parser().parse_args([
        "--mode", "upcycle", "--n-experts", "8",
    ])
    with pytest.raises(ValueError, match="--mode cl_eval --cl-arm B2_PROTO"):
        p35.run_upcycle_or_cpt(args_up)

    # K=8 r=12 arithmetic matches ADR-0027 (6,266,880 / 49,362,560 = 12.70% <= 15%).
    sub = cl_train.BASE_SUBSTRATE
    upper_layers = int(sub["n_layers"]) - 6
    total_k8_r12 = 8 * p35._per_expert_params(
        d_model=int(sub["d_model"]),
        d_ff=int(sub["d_ff"]),
        upper_layers=upper_layers,
        rank=12,
    )
    assert total_k8_r12 == 6_266_880
    cap = p35.check_adr0027_allocated_cap(
        total_k8_r12, p35.CORE_V1_PARAMS, allow_diag_over_cap=False, label="k8_r12"
    )
    assert cap["allocated_pct_of_core"] == pytest.approx(12.70, abs=0.01)
    assert cap["allocated_within_adr0027_15pct"] is True
    assert cap["adr0027_compliant"] is True


def test_b2_proto_k8_r12_smoke_and_t0_cache_isolation(tmp_path: Path, monkeypatch):
    import json
    from test_phase35_upcycle import _make_fake_cl_dirs, _make_fake_upcycle_dir
    from tmt3.cl import t0_cache

    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    cl_dir_use, eval_dir_use, eval_shift_use = _make_fake_cl_dirs(tmp_path)
    data_dir_use = _make_fake_upcycle_dir(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cache_dir = tmp_path / "t0_cache"

    monkeypatch.setenv("TMT_T0_CACHE_DIR", str(cache_dir))
    common = [
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--tiny-model",
        "--data-dir", str(data_dir_use),
        "--cl-data-dir", str(cl_dir_use),
        "--eval-dir", str(eval_dir_use),
        "--eval-shift-dir", str(eval_shift_use),
        "--split-layer", "1",
        "--rank", "12", "--alpha", "24.0",
        "--sim-threshold", "0.20",
        "--freeze-locked-slots", "--reserve-replay-slot", "--replay-slot", "1",
        "--exclude-replay-slots-from-freeze",
        "--batch-size", "2", "--grad-accum", "1", "--steps-per-task", "2",
        "--max-eval-bytes", "4096", "--allow-diag-over-cap",
        "--device", "cpu", "--precision", "fp32", "--seed", "0",
        "--out-dir", str(out_dir), "--log-every", "10",
    ]
    # Cold K=8 r=12 run (saves adapter bundle + populates T0 cache).
    out_k8_cold = out_dir / "k8_cold.json"
    adapter_dir = out_dir / "adapter_k8"
    args_cold = p35.build_parser().parse_args(common + [
        "--n-experts", "8", "--out", str(out_k8_cold),
        "--save-adapter", "--save-adapter-dir", str(adapter_dir),
    ])
    res_cold = p35.run_cl_eval(args_cold)
    assert res_cold["status"] == "COMPLETED"
    assert res_cold["prereg"]["n_experts"] == 8
    assert res_cold["prereg"]["replay_slot"] == 1
    assert res_cold["param_accounting"]["allocated_experts"] == 8
    assert res_cold["param_accounting"]["expert_ranks"] == [12] * 8
    assert res_cold["freeze_locked_slots"]["reserve_replay_slot"] == 1
    assert 1 not in res_cold["freeze_locked_slots"]["frozen_slots_final"]
    # Unused slots (4..7) stay unfilled and unlocked; slot arrays have length 8.
    for st in ("T1", "T2", "T3"):
        skips = res_cold["freeze_locked_slots"]["locked_slot_skipped_by_stage"][st]
        for src_row in skips["by_source"].values():
            assert len(src_row["docs_by_slot"]) == 8
        assert skips["by_source"]["synth"]["docs"] == 0
        assert skips["by_source"]["fw_replay"]["docs"] == 0
        sr = res_cold["training"]["stages"][st]["router"]["source_routing"]
        assert len(res_cold["training"]["stages"][st]["router"]["assignment_counts"]) == 8
        for counts in sr.values():
            assert len(counts) == 8
    for slot in (4, 5, 6, 7):
        assert slot not in res_cold["freeze_locked_slots"]["frozen_slots_final"]
        for st in ("T1", "T2", "T3"):
            assert res_cold["training"]["stages"][st]["router"]["assignment_counts"][slot] == 0
    saved_cfg = json.loads((adapter_dir / "config.json").read_text())
    assert saved_cfg["n_experts"] == 8
    assert saved_cfg["max_experts"] == 8
    assert saved_cfg["reserve_replay_slot"] == 1
    assert saved_cfg["expert_ranks"] == [12] * 8
    manifest = json.loads((adapter_dir / "manifest.json").read_text())
    assert manifest["files"]["adapter.npz"]["sha256"]
    # Verify unused slots in saved adapter.npz remain finite with exact (8, ...) shape and zero B weights.
    arr = np.load(adapter_dir / "adapter.npz")
    moe_keys = [k for k in arr.files if k.startswith("moe.blocks.")]
    assert moe_keys and all(arr[k].shape[0] == 8 for k in moe_keys)
    assert all(bool(np.all(np.isfinite(arr[k]))) for k in moe_keys)
    b_keys = [k for k in moe_keys if k.endswith("_B")]
    assert b_keys and all(float(np.abs(arr[k][4:]).max()) == 0.0 for k in b_keys)
    # Verify #44 upload helper reuses manifest sha256 without importing optional huggingface_hub.
    hash_calls = []
    real_sha = p35._sha256_file
    def counting_sha(path):
        hash_calls.append(Path(path).name)
        return real_sha(path)
    uploaded = []
    class FakeApi:
        def upload_file(self, **kwargs):
            uploaded.append(kwargs["path_in_repo"])
            return SimpleNamespace(commit_url="fake://ok")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeApi))
    monkeypatch.setattr(p35, "_sha256_file", counting_sha)
    p35.upload_adapter_bundle_to_hf(
        adapter_dir,
        repo_id="bakali1/p4b-verify-scratch",
        prefix="phase5_o1_reserve_het/test_k8_r12",
    )
    # _verify_adapter_bundle hashes adapter.npz + config.json once; upload loop hashes manifest.json only.
    assert hash_calls.count("adapter.npz") == 1
    assert hash_calls.count("config.json") == 1
    assert hash_calls.count("manifest.json") == 1
    assert len(uploaded) == 3
    monkeypatch.setattr(p35, "_sha256_file", real_sha)
    # Second K=8 r=12 run matches T0 output deterministically (4 KB fixture is below v2 CE minimum;
    # measured T0 publish/warm/K=4-miss isolation is verified directly via t0_cache.evaluate below).
    out_k8_warm = out_dir / "k8_warm.json"
    args_warm = p35.build_parser().parse_args(common + [
        "--n-experts", "8", "--out", str(out_k8_warm),
    ])
    res_warm = p35.run_cl_eval(args_warm)
    for k in ("T1_eval", "T2_eval", "T3_eval", "fw_retain_eval", "synth_fact_eval", "probes_eval", "probes_eval_shift"):
        assert res_warm["eval"]["T0"][k] == res_cold["eval"]["T0"][k]
    # K=4 omitted == explicit 4 byte-for-byte parity.
    out_k4 = out_dir / "k4.json"
    args_k4 = p35.build_parser().parse_args(common + ["--out", str(out_k4)])
    res_k4 = p35.run_cl_eval(args_k4)
    out_k4_exp = out_dir / "k4_exp.json"
    args_k4_exp = p35.build_parser().parse_args(common + ["--n-experts", "4", "--out", str(out_k4_exp)])
    res_k4_exp = p35.run_cl_eval(args_k4_exp)
    assert "n_experts" not in res_k4["prereg"]
    assert "n_experts" not in res_k4_exp["prereg"]
    assert res_k4["prereg_hash"] == res_k4_exp["prereg_hash"]
    assert res_k4["param_accounting"]["allocated_experts"] == 4
    assert res_k4["derived"]["ACQUIRE"] == res_k4_exp["derived"]["ACQUIRE"]
    assert res_k4["derived"]["RETAIN"] == res_k4_exp["derived"]["RETAIN"]
    assert res_k4["derived"]["BWT"] == res_k4_exp["derived"]["BWT"]
    for st in ("T0", "after_T1", "after_T2", "after_T3"):
        for k in ("T1_eval", "T2_eval", "T3_eval", "fw_retain_eval", "synth_fact_eval", "probes_eval", "probes_eval_shift"):
            assert res_k4["eval"][st][k] == res_k4_exp["eval"][st][k]
    # Fast direct #47 t0_cache isolation check: K=8 r=12 publishes, K=8 hits warm, K=4 misses guard.
    t0_sets = ("T1_eval", "T2_eval", "T3_eval", "fw_retain_eval", "probes_eval", "probes_eval_shift", "synth_fact_eval")
    def _make_stack(n_exp: int):
        pcfg = cl_train.build_pretrain_config(
            substrate=cl_train.TINY_SUBSTRATE, seq_len=int(cl_train.TINY_SUBSTRATE["seq_len"]),
            batch_size=2, precision="fp32", seed=0, out_dir=str(out_dir),
        )
        m = cl_train.build_model(pcfg, device=torch.device("cpu"))
        cfg = moe_experts.ExpertConfig(
            n_experts=n_exp, max_experts=n_exp, rank=12, alpha=24.0, top_k=1,
            routing="proto", split_layer=1, proto_layer=1, sim_threshold=0.20,
            reserve_replay_slot=1, replay_sources=("fw_replay", "synth"),
        )
        st = moe_experts.attach_adapter_moe(m, cfg)
        return m, st
    corpus = cl_data.load_corpus(cl_dir_use)
    p4b_cfg = p35.phase4b.Phase4bConfig(
        arm="B2_PROTO_V2", eval_dir=str(eval_dir_use), eval_shift_dir=str(eval_shift_use),
        max_eval_bytes=4096, precision="fp32", compile=False,
    )
    m8, s8 = _make_stack(8)
    m4, s4 = _make_stack(4)
    def _measured_point(val: float):
        pt = {k: {"status": "MEASURED", "bpb": val, "routed_expert": 1} for k in t0_sets}
        pt["eval_routing"] = {k: {"status": "MEASURED"} for k in t0_sets}
        pt["unpinned_per_query"] = {k: {"status": "MEASURED", "bpb": val} for k in t0_sets}
        pt["proto_eval_timing_ms"] = {"key_extract_ms": 1.0, "proto_assign_ms": 2.0}
        return pt
    calls = []
    kw = dict(
        root=REPO_ROOT, anchor_hash="tiny", slice_mode="disjoint", prefix_len=int(cl_train.TINY_SUBSTRATE["seq_len"]),
        torch=torch, device=torch.device("cpu"), cfg=p4b_cfg, corpus=corpus,
        train=b"t", ngram=b"n", load_probes=p35.phase4a._load_probe_blobs,
        ruler_version=2, n_slices=3, substrate=cl_train.TINY_SUBSTRATE, arm="B2_PROTO", anchor_sha="tiny",
    )
    cache_iso = tmp_path / "t0_iso"
    monkeypatch.setenv("TMT_T0_CACHE_DIR", str(cache_iso))
    p_cold = t0_cache.evaluate(lambda: (calls.append("k8_cold"), _measured_point(1.5))[1], model=m8, stack=s8, **kw)
    p_warm = t0_cache.evaluate(lambda: (calls.append("k8_warm"), _measured_point(9.9))[1], model=m8, stack=s8, **kw)
    p_k4 = t0_cache.evaluate(lambda: (calls.append("k4_miss"), _measured_point(2.5))[1], model=m4, stack=s4, **kw)
    assert calls == ["k8_cold", "k4_miss"]
    assert p_cold["T1_eval"]["bpb"] == 1.5
    assert p_warm["T1_eval"]["bpb"] == 1.5
    assert p_warm["proto_eval_timing_ms"] == {"key_extract_ms": 0.0, "proto_assign_ms": 0.0}
    assert p_k4["T1_eval"]["bpb"] == 2.5
