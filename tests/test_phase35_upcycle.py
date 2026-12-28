"""Comprehensive tests for Phase 3.5 Core-v2 LoRA-Upcycling and handoff."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
for _entry in (REPO_ROOT / "src", TOOLS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import calibrate_phase35_l6_router as p35_calib  # noqa: E402
import run_phase35_upcycle as p35  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.moe import package as moe_package  # noqa: E402
from tmt3.moe import router as moe_router  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE",
)


def test_hf_upload_reuses_verified_bundle_hashes(monkeypatch, tmp_path: Path):
    expected_hashes = {
        "adapter.npz": "a" * 64,
        "config.json": "c" * 64,
    }
    manifest = {
        "files": {
            name: {"sha256": digest, "bytes": 123 + i}
            for i, (name, digest) in enumerate(expected_hashes.items())
        }
    }
    paths_hashed = []
    paths_statted = []
    uploaded = []

    monkeypatch.setattr(
        p35,
        "_verify_adapter_bundle",
        lambda _bundle_dir: (manifest, {}, {}),
    )
    monkeypatch.setattr(Path, "is_file", lambda _path: True)

    def fake_stat(path):
        paths_statted.append(Path(path).name)
        return SimpleNamespace(st_size=456)

    monkeypatch.setattr(Path, "stat", fake_stat)

    def fake_sha256(path):
        paths_hashed.append(Path(path).name)
        return "m" * 64

    monkeypatch.setattr(p35, "_sha256_file", fake_sha256)

    class FakeHfApi:
        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id):
            uploaded.append((Path(path_or_fileobj).name, path_in_repo, repo_id))
            return {"ok": True}

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(HfApi=FakeHfApi),
    )

    result = p35.upload_adapter_bundle_to_hf(
        tmp_path, repo_id="fixture/repo", prefix="adr0006_gap_to_joint/fixture"
    )

    assert paths_hashed == ["manifest.json"]
    assert paths_statted == ["manifest.json"]
    assert [entry["sha256"] for entry in result["uploaded"][:2]] == [
        expected_hashes["adapter.npz"], expected_hashes["config.json"]
    ]
    assert [entry["bytes"] for entry in result["uploaded"][:2]] == [123, 124]
    assert [item[0] for item in uploaded] == list(p35.ADAPTER_BUNDLE_FILES)


def _tiny_cfg(n_layers: int = 4, seed: int = 0):
    sub = dict(cl_train.TINY_SUBSTRATE)
    sub["n_layers"] = n_layers
    return cl_train.build_pretrain_config(
        substrate=sub, seq_len=32, batch_size=2, seed=seed, out_dir="runs/test_p35"
    )


def _make_fake_upcycle_dir(tmp_path: Path) -> Path:
    d = tmp_path / "upcycle_data"
    d.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(p35.DEFAULT_UPCYCLE_FILES):
        text = (f"topic_{idx} sample sentence number {{i}} alpha beta gamma.\n\n" * 60)
        (d / name).write_text(
            "".join(text.format(i=i) for i in range(1)), encoding="utf-8"
        )
    return d


def _make_fake_cl_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    cl_dir = tmp_path / "phase4a"
    ev_dir = tmp_path / "probes" / "eval"
    ev_s_dir = tmp_path / "probes" / "eval_shift"
    cl_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)
    ev_s_dir.mkdir(parents=True, exist_ok=True)

    def docs(prefix: str, n: int = 20) -> str:
        return "\n\n".join(
            f"{prefix} doc {i}: " + " ".join(f"{prefix}_{j}" for j in range(25))
            for i in range(n)
        )

    for task in ("t1", "t2", "t3"):
        (cl_dir / f"{task}.txt").write_text(docs(task, 20), encoding="utf-8")
    (cl_dir / "fw_replay.txt").write_text(docs("fwr", 20), encoding="utf-8")
    (cl_dir / "fw_retain_eval.txt").write_text(docs("fwe", 10), encoding="utf-8")
    train_cards = "\n".join(
        f"card|t{i}|dom{i%2}|The port of Keln{i} is Varu{i}."
        for i in range(6)
    )
    eval_cards = "\n".join(
        f"card|f{i}|dom{i%2}|The capital of Zorg{i} is Blorp{i}."
        for i in range(4)
    )
    (cl_dir / "synth_train.txt").write_text(train_cards + "\n", encoding="utf-8")
    queries = "\n".join(
        f"query|q{i}|f{i}|exact_span|What is the capital of Zorg{i}?|Blorp{i}"
        for i in range(4)
    )
    (cl_dir / "synth_fact_eval.txt").write_text(
        eval_cards + "\n" + queries + "\n", encoding="utf-8"
    )
    (ev_dir / "probe_a.txt").write_text(docs("pa", 8), encoding="utf-8")
    (ev_s_dir / "probe_s.txt").write_text(docs("ps", 8), encoding="utf-8")
    return cl_dir, ev_dir, ev_s_dir


def test_adr0027_param_accounting_l6_and_l8():
    l6 = p35.compute_param_accounting(
        d_model=640, d_ff=1280, n_layers=12, split_layer=6, rank=16,
        k_pre=4, k_cl_active=3, k_total_slots=8, use_shared_expert=True,
    )
    assert l6["per_expert"] == 1_044_480
    assert l6["e_shared_params"] == 1_044_480
    assert l6["routed_pretrain_params"] == 4 * 1_044_480
    assert l6["cosine_router_params"] == 4 * 640
    assert l6["upcycle_within_15pct"] is True
    assert l6["cl_active_routed_params"] == 7 * 1_044_480
    assert l6["cl_active_routed_within_15pct"] is True
    assert l6["cl_active_routed_pct_of_core"] <= 15.0
    # Issue #21: resident/allocated 8 x r16 at L6 is 16.93% (> 15% cap).
    assert l6["cl_allocated_routed_params"] == 8 * 1_044_480
    assert l6["cl_allocated_pct_of_core"] == 16.93
    assert l6["cl_allocated_within_15pct"] is False
    assert l6["adr0027_compliant"] is False

    # 7 resident experts at L6 is 14.81% (<= 15% cap).
    l6_7 = p35.compute_param_accounting(
        d_model=640, d_ff=1280, n_layers=12, split_layer=6, rank=16,
        k_pre=4, k_cl_active=3, k_total_slots=7, use_shared_expert=True,
    )
    assert l6_7["cl_allocated_pct_of_core"] == 14.81
    assert l6_7["cl_allocated_within_15pct"] is True
    assert l6_7["adr0027_compliant"] is True

    # Heterogeneous rank: T1=r32, others=r16 -> 5 * 1,044,480 / 49,362,560 = 10.58% (PASS).
    l6_het = p35.compute_param_accounting(
        d_model=640, d_ff=1280, n_layers=12, split_layer=6, rank=16,
        k_pre=0, k_cl_active=4, k_total_slots=4, use_shared_expert=False,
        expert_ranks=(32, 16, 16, 16),
    )
    assert l6_het["cl_allocated_routed_params"] == 5_222_400
    assert l6_het["cl_allocated_pct_of_core"] == 10.58
    assert l6_het["cl_allocated_within_15pct"] is True
    assert l6_het["adr0027_compliant"] is True
    het_check = p35.check_adr0027_allocated_cap(
        l6_het["cl_allocated_routed_params"], p35.CORE_V1_PARAMS, label="het_t1_r32"
    )
    assert het_check["allocated_within_adr0027_15pct"] is True
    assert het_check["adr0027_compliant"] is True

    # Hard guard rejects 8 x r16 L6 (16.93%) and r=64 diagnostic ceiling unless opted in.
    with pytest.raises(ValueError, match="ADR-0027 15%"):
        p35.check_adr0027_allocated_cap(
            8 * 1_044_480, p35.CORE_V1_PARAMS, label="l6_8x_r16"
        )
    # Replay is a resident expert and is included in the actual allocation sum.
    assert p35.CORE_V1_PARAMS == 49_362_560
    fit_k8 = p35.check_adr0027_allocated_cap(
        8 * 430_080, p35.CORE_V1_PARAMS, label="k8_including_replay"
    )
    assert fit_k8["allocated_within_adr0027_15pct"] is True
    assert fit_k8["allocated_pct_of_core"] == 6.97
    over = p35.check_adr0027_allocated_cap(
        8 * 1_044_480, p35.CORE_V1_PARAMS, allow_diag_over_cap=True, label="l6_8x_r16"
    )
    assert over["allocated_within_adr0027_15pct"] is False
    assert over["adr0027_compliant"] is False
    assert over["allow_diag_over_cap"] is True
    with pytest.raises(ValueError, match="ADR-0027 15%"):
        p35.check_adr0027_allocated_cap(
            4 * 2_088_960 * 2, p35.CORE_V1_PARAMS, label="l6_4x_r64"
        )

    l8 = p35.compute_param_accounting(
        d_model=640, d_ff=1280, n_layers=12, split_layer=8, rank=16,
        k_pre=4, k_cl_active=3, k_total_slots=8, use_shared_expert=True,
    )
    assert l8["per_expert"] == 696_320
    assert l8["cl_allocated_within_15pct"] is True
    assert l8["adr0027_compliant"] is True


@requires_torch
def test_cosine_router_ste_grad_and_aux_loss_free_balance():
    torch.manual_seed(0)
    cfg = moe_router.RouterConfig(
        n_experts=4,
        top_k=1,
        mode="cosine",
        cosine_scale=16.0,
        aux_loss_free_balance=True,
        bias_update_rate=0.05,
        balance_bias_clip=1.0,
    )
    r = moe_router.MoERouter(16, cfg)
    assert r.cosine_weight.param_role == "router"
    protos = r.normalized_prototypes()
    norms = protos.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)

    # STE: forward weight is exact 1.0, backward sends nonzero grad to cosine_weight
    pooled = torch.randn(6, 16, requires_grad=True)
    out = r.route(pooled)
    assert out.aux_loss is None
    assert torch.allclose(out.top_weights, torch.ones(6, 1), atol=1e-6)
    loss = (out.top_weights * torch.arange(1.0, 7.0)[:, None]).sum()
    loss.backward()
    assert r.cosine_weight.grad is not None
    assert float(r.cosine_weight.grad.norm()) > 0.0
    assert pooled.grad is not None

    # Aux-loss-free bias update: over-loaded expert 0 gets negative bias nudge
    ptr_before = int(r.cosine_bias.data_ptr())
    r.update_balance_bias([10, 0, 0, 0])
    assert int(r.cosine_bias.data_ptr()) == ptr_before
    assert float(r.cosine_bias[0]) < 0.0
    assert float(r.cosine_bias[1]) > 0.0
    assert abs(float(r.cosine_bias.mean())) < 1e-6

    # Switch aux fallback works when aux_loss_free_balance=False
    cfg_sw = moe_router.RouterConfig(
        n_experts=4, top_k=1, mode="cosine", aux_loss_free_balance=False, aux_alpha=0.01
    )
    r_sw = moe_router.MoERouter(16, cfg_sw)
    out_sw = r_sw.route(torch.randn(4, 16))
    assert out_sw.aux_loss is not None and out_sw.aux_loss.requires_grad


@requires_torch
def test_split_trunk_shared_expert_dropout_and_fold_equivalence():
    torch.manual_seed(0)
    cfg = _tiny_cfg(n_layers=4, seed=7)
    model = pretrain.ArmModel(cfg)
    ecfg = moe_experts.ExpertConfig(
        n_experts=4,
        max_experts=4,
        rank=4,
        alpha=8.0,
        top_k=1,
        routing="cosine",
        split_layer=2,
        use_shared_expert=True,
        adapter_dropout=0.2,
        aux_loss_free_balance=True,
        seed=7,
    )
    stack = moe_experts.attach_adapter_moe(model, ecfg)
    # Only upper layers (2, 3) get LoRA blocks
    assert len(stack.blocks) == 2
    assert len(stack.shared_blocks) == 2

    # Make e_shared and routed expert 0 non-zero
    with torch.no_grad():
        for b in stack.shared_blocks:
            for name, p in b.named_parameters():
                if name.endswith("_B"):
                    p.normal_(0.0, 0.05)
        for b in stack.blocks:
            for name, p in b.named_parameters():
                if name.endswith("_B"):
                    p.normal_(0.0, 0.05)

    ids = torch.randint(0, 256, (2, 16))
    model.eval()
    stack.set_routed_keep(1.0)
    with torch.no_grad():
        y_full = model(ids)
    stack.set_routed_keep(0.0)
    with torch.no_grad():
        y_shared_only = model(ids)
    # Dropout changes output because routed delta is zeroed while e_shared stays on
    assert not torch.allclose(y_full, y_shared_only, atol=1e-4)

    # Folding e_shared into base produces bit-close logits for base' == base + e_shared
    hash_before = moe_experts.compute_core_version_hash(model)
    fold_info = stack.fold_shared_into_base_(model)
    assert fold_info["folded"] is True
    assert fold_info["layers_folded"] == [2, 3]
    hash_after = moe_experts.compute_core_version_hash(model)
    assert hash_before != hash_after
    assert fold_info["core_version_hash"] == hash_after

    stack.set_routed_keep(0.0)
    with torch.no_grad():
        y_folded = model(ids)
    assert torch.allclose(y_shared_only, y_folded, atol=1e-5, rtol=1e-5)


@requires_torch
def test_locked_pretrain_experts_stay_immutable():
    torch.manual_seed(0)
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=1))
    stack = moe_experts.attach_adapter_moe(
        model,
        moe_experts.ExpertConfig(
            n_experts=4, max_experts=4, rank=4, alpha=8.0,
            routing="cosine", split_layer=2, seed=1,
        ),
    )
    for name, param in model.named_parameters():
        if not name.startswith("moe."):
            param.requires_grad_(True)
    opt, _ = p35.build_upcycle_optimizer(model, stack, base_lr=5e-5, adapter_lr=3e-4, weight_decay=0.1)
    # Verify ADR-0011: router group has wd=0.0, weight groups have wd=0.1
    role_wd = {g["role"]: g["weight_decay"] for g in opt.param_groups}
    assert role_wd["router"] == 0.0
    assert role_wd["base_weight"] == 0.1
    assert role_wd["adapter_weight"] == 0.1

    before_0 = stack.export_expert_state(0)
    ids = torch.randint(0, 256, (2, 16))
    logits = model(ids)
    logits.sum().backward()
    stack.protect_unselected(opt, selected={0, 1, 2, 3}, locked={0})
    opt.step()
    stack.restore_unselected(opt)
    after_0 = stack.export_expert_state(0)
    for k in before_0:
        assert torch.equal(before_0[k], after_0[k]), k


@requires_torch
def test_end_to_end_tiny_upcycle_cpt_cl_handoff_and_prereg(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    out_dir = tmp_path / "out"

    # Prereg reproducibility x2
    a1 = p35.build_parser().parse_args([
        "--mode", "upcycle", "--data-dir", str(up_dir), "--out-dir", str(out_dir),
        "--split-layer", "1", "--tiny-model", "--dry-run", "--print-prereg-hash",
    ])
    h1 = p35.run_upcycle_or_cpt(a1)["prereg_hash"]
    h2 = p35.run_upcycle_or_cpt(a1)["prereg_hash"]
    assert h1 == h2 and len(h1) == 64

    # Check UpcycleStream determinism between upcycle & cpt
    s1 = p35.UpcycleStream(up_dir, seq_len=32, batch_size=2, grad_accum=2, steps=2, seed=0)
    s2 = p35.UpcycleStream(up_dir, seq_len=32, batch_size=2, grad_accum=2, steps=2, seed=0)
    x1, y1, c1 = s1.batch_for_step(0)
    x2, y2, c2 = s2.batch_for_step(0)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2) and np.array_equal(c1, c2)

    # Run tiny upcycle (2 steps)
    up_args = p35.build_parser().parse_args([
        "--mode", "upcycle", "--data-dir", str(up_dir), "--out-dir", str(out_dir),
        "--split-layer", "1", "--batch-size", "2", "--grad-accum", "1",
        "--max-steps", "2", "--rank", "4", "--alpha", "8.0",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ])
    up_res = p35.run_upcycle_or_cpt(up_args)
    assert up_res["status"] == "COMPLETED"
    core_v2_ckpt = Path(up_res["checkpoints"]["core"]["path"])
    core_v2_pkg = Path(up_res["checkpoints"]["pretrain_package"]["path"])
    assert core_v2_ckpt.is_file() and core_v2_pkg.is_file()

    # Run tiny CPT null control (2 steps)
    cpt_args = p35.build_parser().parse_args([
        "--mode", "cpt", "--data-dir", str(up_dir), "--out-dir", str(out_dir),
        "--split-layer", "1", "--batch-size", "2", "--grad-accum", "1",
        "--max-steps", "2", "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ])
    cpt_res = p35.run_upcycle_or_cpt(cpt_args)
    assert cpt_res["status"] == "COMPLETED"
    cpt_ckpt = Path(cpt_res["checkpoints"]["core"]["path"])
    assert cpt_ckpt.is_file()

    # CL handoff: B2_COSINE_PROTO on Core-v2
    cl_args = p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B2_COSINE_PROTO",
        "--base-checkpoint", str(core_v2_ckpt),
        "--core-v2-package", str(core_v2_pkg),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--out-dir", str(out_dir),
        "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
        "--batch-size", "2", "--grad-accum", "1",
        "--steps-per-task", "1", "--max-steps", "1",
        "--max-eval-bytes", "80100",
        "--allow-diag-over-cap",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ])
    cl_res = p35.run_cl_eval(cl_args)
    assert cl_res["status"] == "COMPLETED"
    assert cl_res["param_accounting"]["allow_diag_over_cap"] is True
    assert cl_res["param_accounting"]["allocated_within_adr0027_15pct"] is False
    assert cl_res["locked_pretrain_slots"] == [0, 1, 2, 3]
    proto_rep = cl_res["training"]["stages"]["T1"]["router"]["proto"]
    assert proto_rep["locked_slots"][:4] == [0, 1, 2, 3]
    assert cl_res["sim_diagnostics"] is not None

    # CL null control: B2_PROTO on Core-v1-CPT
    cpt_cl_args = p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--base-checkpoint", str(cpt_ckpt),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--out-dir", str(out_dir),
        "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
        "--batch-size", "2", "--grad-accum", "1",
        "--steps-per-task", "1", "--max-steps", "1",
        "--max-eval-bytes", "80100",
        "--allow-diag-over-cap",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ])
    cpt_cl_res = p35.run_cl_eval(cpt_cl_args)
    assert cpt_cl_res["status"] == "COMPLETED"


@requires_torch
def test_centered_proto_normalize_parity_and_set_proto_mean_invariants():
    torch.manual_seed(42)
    d = 12
    rcfg = moe_router.RouterConfig(
        n_experts=4,
        top_k=1,
        mode="proto",
        proto_layer=2,
        sim_threshold=0.50,
        centroid_update="running_mean",
        ema_mode="standard",
        claim_block=1,
        lock_at_stage_end=True,
    )
    r = moe_router.MoERouter(d, rcfg)
    assert r.proto_report()["centered"] is False
    assert r.proto_report()["proto_mean_norm"] == 0.0

    # Validation: shape mismatch & non-finite values rejected
    with pytest.raises(ValueError, match="shape"):
        r.set_proto_mean(torch.zeros(d + 1))
    with pytest.raises(ValueError, match="shape"):
        r.set_proto_mean(torch.zeros(1, d))
    bad = torch.zeros(d)
    bad[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        r.set_proto_mean(bad)
    bad_inf = torch.zeros(d)
    bad_inf[1] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        r.set_proto_mean(bad_inf)

    # In-place data_ptr preservation
    mu = torch.linspace(-2.0, 3.0, d)
    ptr_before = int(r.proto_mean.data_ptr())
    r.set_proto_mean(mu)
    assert int(r.proto_mean.data_ptr()) == ptr_before
    rep = r.proto_report()
    assert rep["centered"] is True
    assert rep["proto_mean_norm"] == pytest.approx(float(mu.norm().item()), rel=1e-6)

    # Exact cos(h - mu, c - mu) parity for seed_centroid, train (update=True), and eval (update=False)
    c0_raw = torch.randn(d) + 5.0
    c1_raw = torch.randn(d) - 5.0
    c0_unit = torch.nn.functional.normalize(c0_raw - mu, dim=-1)
    c1_unit = torch.nn.functional.normalize(c1_raw - mu, dim=-1)

    r.seed_centroid(0, c0_raw)
    r.seed_centroid(1, c1_raw)
    assert torch.allclose(r.proto_centroids[0], c0_unit, atol=1e-6)
    assert torch.allclose(r.proto_centroids[1], c1_unit, atol=1e-6)

    probes = torch.randn(16, d) + 2.5
    p_unit = torch.nn.functional.normalize(probes - mu[None, :], dim=-1)
    expected_sims = p_unit @ torch.stack([c0_unit, c1_unit], dim=0).T
    expected_idx = expected_sims.argmax(dim=-1)

    # Eval (update=False) must match exact centered cosine argmax without mutating counts
    counts_before = r.proto_counts.clone()
    eval_idx = r.proto_assign(probes, update=False).reshape(-1)
    assert torch.equal(eval_idx, expected_idx)
    assert torch.equal(r.proto_counts, counts_before)

    # Train (update=True) with single doc matching slot 0 vs far doc below threshold
    near_c0 = mu + 3.0 * (c0_raw - mu)  # exact cos == 1.0 after centering
    train_idx = r.proto_assign(near_c0.reshape(1, -1), update=True).reshape(-1)
    assert int(train_idx[0]) == 0
    assert int(r.proto_counts[0]) == int(counts_before[0]) + 1

    # Orthogonal vector to both c0_unit & c1_unit claims slot 2 (sim < 0.50)
    proj = (
        torch.dot(torch.randn(d), c0_unit) * c0_unit
        + torch.dot(torch.randn(d), c1_unit) * c1_unit
    )
    basis = torch.stack([c0_unit, c1_unit], dim=0)
    raw_orth = torch.randn(d)
    for b in basis:
        raw_orth = raw_orth - torch.dot(raw_orth, b) * b
    raw_orth = raw_orth / raw_orth.norm()
    del proj
    h_orth = mu + 2.0 * raw_orth
    claim_idx = r.proto_assign(h_orth.reshape(1, -1), update=True, stage="T1", step=1).reshape(-1)
    assert int(claim_idx[0]) == 2
    assert torch.allclose(r.proto_centroids[2], raw_orth, atol=1e-5)

    # reset_proto default keeps proto_mean; reset_mean=True zeroes it
    r.reset_proto()
    assert r.proto_report()["centered"] is True
    r.reset_proto(reset_mean=True)
    assert r.proto_report()["centered"] is False


@requires_torch
def test_centered_proto_package_roundtrip_and_legacy_compat(tmp_path: Path):
    torch.manual_seed(0)

    def _make_proto_stack():
        model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=3))
        ecfg = moe_experts.ExpertConfig(
            n_experts=4, max_experts=4, rank=4, alpha=8.0, top_k=1,
            routing="proto", proto_layer=2, sim_threshold=0.50,
            centroid_update="running_mean", ema_mode="standard",
            claim_block=4, claim_block_mode="consecutive",
            lock_at_stage_end=True, split_layer=2, seed=3,
        )
        return model, moe_experts.attach_adapter_moe(model, ecfg)

    # 1) Legacy uncentered package: proto_mean NOT emitted in keys
    _, legacy_stack = _make_proto_stack()
    legacy_params, _ = moe_package.collect_package_state(legacy_stack)
    assert "moe.router.proto_mean" not in legacy_params
    legacy_pkg = tmp_path / "legacy_pkg.npz"
    base_meta = {"sha256": "0" * 64, "tag": "tiny-base"}
    lora_meta = {"rank": 4, "alpha": 8.0}
    moe_package.save_adapter_package(
        legacy_pkg,
        stack=legacy_stack,
        base_checkpoint=base_meta,
        lora_config=lora_meta,
        tag="legacy-test",
    )

    # Loading legacy package into a stack with non-zero proto_mean clears it & preserves data_ptr
    _, target_stack = _make_proto_stack()
    target_ptr = int(target_stack.router.proto_mean.data_ptr())
    target_stack.set_proto_mean(torch.ones(target_stack.router.d_model))
    loaded_legacy = moe_package.load_adapter_package(legacy_pkg)
    assert "router.proto_mean" not in loaded_legacy.router
    target_stack.hotswap_router_(loaded_legacy.router)
    assert int(target_stack.router.proto_mean.data_ptr()) == target_ptr
    assert target_stack.router.proto_report()["centered"] is False

    # 2) Centered package round-trip: proto_mean saved, verified in router_keys, restored in place
    _, centered_stack = _make_proto_stack()
    mu = torch.linspace(-1.0, 2.0, centered_stack.router.d_model)
    centered_stack.set_proto_mean(mu)
    centered_stack.router.seed_centroid(0, torch.randn(centered_stack.router.d_model))
    c_params, _ = moe_package.collect_package_state(centered_stack)
    assert "moe.router.proto_mean" in c_params
    centered_pkg = tmp_path / "centered_pkg.npz"
    moe_package.save_adapter_package(
        centered_pkg,
        stack=centered_stack,
        base_checkpoint=base_meta,
        lora_config=lora_meta,
        tag="centered-test",
    )

    _, dst_stack = _make_proto_stack()
    dst_ptr = int(dst_stack.router.proto_mean.data_ptr())
    loaded_c = moe_package.load_adapter_package(centered_pkg)
    assert "router.proto_mean" in loaded_c.router
    dst_stack.restore_proto_state_(
        {
            k.removeprefix("router."): v
            for k, v in loaded_c.router.items()
            if k.startswith("router.proto_")
        }
    )
    assert int(dst_stack.router.proto_mean.data_ptr()) == dst_ptr
    assert torch.allclose(dst_stack.router.proto_mean, mu, atol=1e-6)
    assert dst_stack.router.proto_report()["centered"] is True


@requires_torch
def test_compute_phase35_l6_mean_zero_leakage(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    # Plant poison eval files that must NEVER be touched
    (up_dir / "t1_eval.txt").write_text("POISON_EVAL_CONTENT" * 200, encoding="utf-8")
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=5))

    orig_read_bytes = Path.read_bytes
    accessed: list[str] = []

    def tracking_read_bytes(self: Path) -> bytes:
        accessed.append(self.name)
        assert "eval" not in self.name.lower(), f"leakage: accessed {self}"
        return orig_read_bytes(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Path, "read_bytes", tracking_read_bytes)
        res = p35_calib.compute_phase35_l6_mean(
            model, up_dir, layer=2, n_windows_per_file=8, seq_len=32, seed=0, batch_size=4
        )
    assert set(accessed) == set(p35.DEFAULT_UPCYCLE_FILES)
    assert res["n_windows_total"] == 5 * 8
    assert res["proto_mean_norm"] > 0.0
    assert len(res["proto_mean_sha256"]) == 64

    # Direct eval-path guard rejects *_eval* and probes/
    with pytest.raises(ValueError, match="zero-leakage"):
        p35_calib.extract_phase35_hidden_states(
            model, up_dir, layer=2, n_windows_per_file=2, seq_len=32, files=("t1_eval.txt",)
        )


@requires_torch
def test_tiny_cl_eval_centered_l6_proto_end_to_end(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    out_dir = tmp_path / "centered_out"

    # Prereg reproducibility x2 (and distinct from uncentered)
    base_argv = [
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--data-dir", str(up_dir),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--out-dir", str(out_dir),
        "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
        "--sim-threshold", "0.50",
        "--centroid-windows-per-file", "8",
        "--centroid-seed", "0",
        "--batch-size", "2", "--grad-accum", "1",
        "--steps-per-task", "1", "--max-steps", "1",
        "--max-eval-bytes", "80100",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ]
    a_c1 = p35.build_parser().parse_args(base_argv + ["--centered-l6-proto", "--print-prereg-hash"])
    a_u = p35.build_parser().parse_args(base_argv + ["--print-prereg-hash"])
    h_c1 = p35.run_cl_eval(a_c1)["prereg_hash"]
    h_c2 = p35.run_cl_eval(a_c1)["prereg_hash"]
    h_u = p35.run_cl_eval(a_u)["prereg_hash"]
    assert h_c1 == h_c2 and len(h_c1) == 64
    assert h_c1 != h_u

    # End-to-end centered B2_PROTO CL eval
    run_args = p35.build_parser().parse_args(base_argv + ["--centered-l6-proto", "--allow-diag-over-cap"])
    res = p35.run_cl_eval(run_args)
    assert res["status"] == "COMPLETED"
    cmeta = res["centered_l6_proto"]
    assert cmeta["enabled"] is True
    assert cmeta["layer"] == 1
    assert cmeta["windows_per_file"] == 8
    assert cmeta["proto_mean_norm"] > 0.0
    assert len(cmeta["proto_mean_sha256"]) == 64
    assert set(cmeta["phase35_data_files"].keys()) == set(p35.DEFAULT_UPCYCLE_FILES)
    assert res["training"]["dropped_fraction"] == 0.0
    proto_rep = res["training"]["stages"]["T1"]["router"]["proto"]
    assert proto_rep["centered"] is True
    assert proto_rep["proto_mean_norm"] == pytest.approx(cmeta["proto_mean_norm"], rel=1e-6)
    assert res["training"]["stages"]["T1"]["router"]["dropped_fraction"] == 0.0

    # Per-eval-set slot histograms recorded for every eval point
    for ep in ("T0", "after_T1", "after_T2", "after_T3"):
        er = res["eval"][ep]["eval_routing"]
        for key in ("T1_eval", "T2_eval", "T3_eval", "fw_retain_eval", "probes_eval", "probes_eval_shift", "synth_fact_eval"):
            assert key in er, f"missing {key} in {ep}.eval_routing"
            assert len(er[key]["counts"]) == 4
            assert sum(er[key]["counts"]) == er[key]["n_windows"]

    # Reject --centered-l6-proto with wrong --cl-arm
    bad_args = p35.build_parser().parse_args(
        ["--mode", "cl_eval", "--cl-arm", "B0", "--centered-l6-proto", "--tiny-model"]
    )
    with pytest.raises(ValueError, match="B2_PROTO"):
        p35.run_cl_eval(bad_args)


@requires_torch
def test_cl_train_mean_determinism_finite_and_distinct_from_phase35(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, _ev_dir, _ev_s_dir = _make_fake_cl_dirs(tmp_path)
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=7))
    kw = dict(layer=2, seed=0, seq_len=32, batch_size=4)
    a = p35_calib.compute_cl_train_l6_mean(
        model, cl_dir, windows_per_source=8, **kw
    )
    b = p35_calib.compute_cl_train_l6_mean(
        model, cl_dir, windows_per_source=8, **kw
    )
    assert a["proto_mean_source"] == "cl_train"
    assert a["windows_per_source"] == 8
    assert a["n_windows_total"] == 4 * 8
    assert set(a["per_source_windows"]) == {"T1", "T2", "T3", "fw_replay"}
    assert all(v == 8 for v in a["per_source_windows"].values())
    assert np.isfinite(a["proto_mean"]).all()
    assert a["proto_mean_norm"] > 0.0
    assert len(a["proto_mean_sha256"]) == 64
    assert a["proto_mean_sha256"] == b["proto_mean_sha256"]
    assert np.array_equal(a["proto_mean"], b["proto_mean"])
    assert set(a["cl_train_data_identity"]["files"]) == {"T1", "T2", "T3", "fw_replay"}
    for info in a["cl_train_data_identity"]["files"].values():
        assert info["bytes"] > 0 and len(info["sha256"]) == 64

    p35 = p35_calib.compute_phase35_l6_mean(
        model, up_dir, n_windows_per_file=8, **kw
    )
    assert a["proto_mean_sha256"] != p35["proto_mean_sha256"]
    assert not np.allclose(a["proto_mean"], p35["proto_mean"])


@requires_torch
def test_cl_train_mean_leakage_guard_rejects_bad_paths(tmp_path: Path):
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=8))
    for token in ("eval", "probe", "shift"):
        bad_dir = tmp_path / f"bad_{token}_dir"
        with pytest.raises(ValueError, match="zero-leakage"):
            p35_calib.compute_cl_train_l6_mean(
                model, bad_dir, layer=2, windows_per_source=4, seq_len=32
            )


@requires_torch
def test_proto_mean_source_prereg_hashes(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    base = [
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--data-dir", str(up_dir),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--out-dir", str(tmp_path / "out"),
        "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
        "--sim-threshold", "0.20",
        "--centroid-windows-per-file", "8", "--centroid-seed", "0",
        "--batch-size", "2", "--grad-accum", "1",
        "--steps-per-task", "1", "--max-steps", "1",
        "--max-eval-bytes", "80100",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
        "--centered-l6-proto", "--print-prereg-hash",
    ]
    h_default = p35.run_cl_eval(p35.build_parser().parse_args(base))["prereg_hash"]
    a_explicit = p35.build_parser().parse_args(base + ["--proto-mean-source", "phase35"])
    h_explicit = p35.run_cl_eval(a_explicit)["prereg_hash"]
    assert h_default == h_explicit

    # cl_train does not require --data-dir
    cl_base = [x for x in base if x != "--data-dir" and x != str(up_dir)]
    cl_argv = cl_base + ["--proto-mean-source", "cl_train"]
    h_c1 = p35.run_cl_eval(p35.build_parser().parse_args(cl_argv))["prereg_hash"]
    h_c2 = p35.run_cl_eval(p35.build_parser().parse_args(cl_argv))["prereg_hash"]
    assert h_c1 == h_c2 and len(h_c1) == 64
    assert h_c1 != h_default


def test_proto_mean_source_cl_train_requires_centered_l6():
    args = p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--proto-mean-source", "cl_train", "--tiny-model",
    ])
    with pytest.raises(ValueError, match="centered-l6-proto"):
        p35.run_cl_eval(args)


@requires_torch
def test_freeze_locked_slots_bit_exact_adamw_with_wd_and_primed_momentum():
    """Locked slots stay bit-for-bit identical under AdamW with wd>0 + primed momentum."""
    torch.manual_seed(11)
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=11))
    stack = moe_experts.attach_adapter_moe(
        model,
        moe_experts.ExpertConfig(
            n_experts=4, max_experts=4, rank=4, alpha=8.0,
            routing="proto", proto_layer=2, sim_threshold=0.5,
            centroid_update="running_mean", ema_mode="standard",
            claim_block=1, lock_at_stage_end=True,
            split_layer=2, seed=11,
        ),
    )
    expert_params = [p for p in stack.expert_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": expert_params, "lr": 1e-2, "weight_decay": 0.1}],
        betas=(0.9, 0.95),
    )

    # Prime AdamW momentum (exp_avg / exp_avg_sq) and weights on BOTH slot 0 and slot 1.
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        stack.router._proto_idx = torch.tensor([[0], [1]], dtype=torch.long)
        ids = torch.randint(0, 256, (2, 16))
        loss = model(ids).mean()
        loss.backward()
        p35._apply_freeze_step_guard(
            stack, opt, expert_params,
            selected_union={0, 1}, frozen_slots=set(), grad_clip=1.0,
        )

    # Sanity: AdamW state is non-zero / primed on slot 0 before locking.
    snap_0 = stack.export_expert_state(0)
    snap_1 = stack.export_expert_state(1)
    primed_m = {}
    primed_v = {}
    nonzero_state_seen = False
    for name, p in stack.named_parameters():
        if name.startswith("blocks."):
            st = opt.state[p]
            primed_m[name] = st["exp_avg"][0].detach().clone()
            primed_v[name] = st["exp_avg_sq"][0].detach().clone()
            if float(primed_m[name].abs().max().item()) > 0.0:
                nonzero_state_seen = True
    assert nonzero_state_seen

    # Now freeze slot 0 and run mixed steps where leaked docs route to slot 0 + slot 1.
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        stack.router._proto_idx = torch.tensor([[0], [1]], dtype=torch.long)
        ids = torch.randint(0, 256, (2, 16))
        loss = model(ids).mean()
        loss.backward()
        stepped, zeroed = p35._apply_freeze_step_guard(
            stack, opt, expert_params,
            selected_union={0, 1}, frozen_slots={0}, grad_clip=1.0,
        )
        assert stepped is True and zeroed > 0

    after_0 = stack.export_expert_state(0)
    after_1 = stack.export_expert_state(1)
    for k in snap_0:
        assert torch.equal(snap_0[k], after_0[k]), f"slot 0 drifted on {k}"
    assert any(not torch.equal(snap_1[k], after_1[k]) for k in snap_1), "slot 1 must update"
    for name, p in stack.named_parameters():
        if name.startswith("blocks."):
            st = opt.state[p]
            assert torch.equal(primed_m[name], st["exp_avg"][0]), f"exp_avg drifted on {name}"
            assert torch.equal(primed_v[name], st["exp_avg_sq"][0]), f"exp_avg_sq drifted on {name}"


@requires_torch
def test_freeze_locked_slots_all_locked_batch_safe():
    """All-locked steps skip optimizer step cleanly with zero NaNs or state drift."""
    torch.manual_seed(17)
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=17))
    stack = moe_experts.attach_adapter_moe(
        model,
        moe_experts.ExpertConfig(
            n_experts=4, max_experts=4, rank=4, alpha=8.0,
            routing="proto", proto_layer=2, sim_threshold=0.5,
            centroid_update="running_mean", ema_mode="standard",
            claim_block=1, lock_at_stage_end=True,
            split_layer=2, seed=17,
        ),
    )
    expert_params = [p for p in stack.expert_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": expert_params, "lr": 1e-2, "weight_decay": 0.1}],
        betas=(0.9, 0.95),
    )

    # Prime state on slot 0 and slot 1.
    opt.zero_grad(set_to_none=True)
    stack.router._proto_idx = torch.tensor([[0], [1]], dtype=torch.long)
    loss0 = model(torch.randint(0, 256, (2, 16))).mean()
    loss0.backward()
    stepped0, _ = p35._apply_freeze_step_guard(
        stack, opt, expert_params,
        selected_union={0, 1}, frozen_slots=set(), grad_clip=1.0,
    )
    assert stepped0 is True
    steps_before = {id(p): int(opt.state[p]["step"].item()) for p in expert_params}
    snap_0 = stack.export_expert_state(0)
    snap_1 = stack.export_expert_state(1)

    # Multi-microbatch all-locked step (only frozen slots {0, 1} routed).
    opt.zero_grad(set_to_none=True)
    for slot in (0, 1):
        stack.router._proto_idx = torch.tensor([[slot], [slot]], dtype=torch.long)
        loss = model(torch.randint(0, 256, (2, 16))).mean()
        assert torch.isfinite(loss)
        loss.backward()
    stepped, zeroed = p35._apply_freeze_step_guard(
        stack, opt, expert_params,
        selected_union={0, 1}, frozen_slots={0, 1}, grad_clip=1.0,
    )
    assert stepped is False and zeroed == 0
    assert all(p.grad is None for p in expert_params)
    for p in expert_params:
        assert int(opt.state[p]["step"].item()) == steps_before[id(p)]
    after_0 = stack.export_expert_state(0)
    after_1 = stack.export_expert_state(1)
    for k in snap_0:
        assert torch.equal(snap_0[k], after_0[k])
        assert torch.equal(snap_1[k], after_1[k])


@requires_torch
def test_freeze_locked_slots_w1_and_r3b_fw_replay_semantics():
    """Verify dominant-task-slot freezing semantics for both W1 and r3b."""
    # W1 (cl_train, th=0.20): slot 1 is fw_replay's own slot across all stages;
    # only completed task dominant slots (0, then 2, then 3) get frozen.
    w1_frozen: set[int] = set()
    w1_stages = [
        ("T1", {"task": [3121, 6, 0, 0], "fw_replay": [38, 1158, 0, 0], "synth": [26, 451, 0, 0]}),
        ("T2", {"task": [8, 507, 2587, 0], "fw_replay": [11, 1013, 205, 0], "synth": [0, 469, 0, 0]}),
        ("T3", {"task": [6, 14, 38, 3064], "fw_replay": [14, 905, 185, 75], "synth": [0, 499, 0, 0]}),
    ]
    w1_history = []
    for _st, src in w1_stages:
        dom = p35._resolve_stage_dominant_task_slot(src)
        assert dom is not None
        w1_frozen.add(dom)
        w1_history.append(sorted(w1_frozen))
    assert w1_history == [[0], [0, 2], [0, 2, 3]]
    assert 1 not in w1_history[0]  # fw_replay slot 1 stays trainable in T2/T3

    # r3b (phase35, th=0.50): slot 1 is fw_replay in T1 AND T2's dominant slot!
    # It must stay trainable entering T2, then freeze right after T2 to protect T2 during T3.
    r3b_frozen: set[int] = set()
    r3b_stages = [
        ("T1", {"task": [2846, 67, 214, 0], "fw_replay": [5, 1191, 0, 0], "synth": [1, 476, 0, 0]}),
        ("T2", {"task": [0, 3099, 3, 0], "fw_replay": [1, 1228, 0, 0], "synth": [0, 469, 0, 0]}),
        ("T3", {"task": [0, 47, 3, 3072], "fw_replay": [0, 1082, 0, 97], "synth": [0, 499, 0, 0]}),
    ]
    r3b_history = []
    for _st, src in r3b_stages:
        dom = p35._resolve_stage_dominant_task_slot(src)
        assert dom is not None
        r3b_frozen.add(dom)
        r3b_history.append(sorted(r3b_frozen))
    assert r3b_history == [[0], [0, 1], [0, 1, 3]]
    assert 1 not in r3b_history[0]  # slot 1 stays trainable for T2!
    assert 1 in r3b_history[1]      # slot 1 frozen after T2 to protect T2 during T3!


@requires_torch
def test_freeze_locked_slots_mixed_rank_zero_grads():
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=23))
    stack = moe_experts.attach_adapter_moe(
        model,
        moe_experts.ExpertConfig(
            n_experts=4, max_experts=4, rank=4, alpha=8.0,
            expert_ranks=(2, 4, 2, 4), expert_alphas=(4.0, 8.0, 4.0, 8.0),
            routing="proto", proto_layer=2, sim_threshold=0.5,
            split_layer=2, seed=23,
        ),
    )
    for p in stack.expert_parameters():
        p.grad = torch.ones_like(p)
    zeroed = stack.zero_locked_grads({1, 2})
    assert zeroed > 0
    for block in stack.blocks:
        for group in block._groups:
            experts = group["experts"]
            for p in group["params"].values():
                for pos, e in enumerate(experts):
                    if e in (1, 2):
                        assert float(p.grad[pos].abs().max().item()) == 0.0
                    else:
                        assert float(p.grad[pos].abs().min().item()) == 1.0


@requires_torch
def test_freeze_locked_slots_end_to_end_tiny_cl_and_prereg(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    base = [
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--data-dir", str(up_dir),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--out-dir", str(tmp_path / "out"),
        "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
        "--sim-threshold", "0.50",
        "--centroid-windows-per-file", "8", "--centroid-seed", "0",
        "--batch-size", "2", "--grad-accum", "1",
        "--steps-per-task", "2", "--max-steps", "6",
        "--max-eval-bytes", "80100",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
        "--centered-l6-proto",
    ]
    h_off = p35.run_cl_eval(p35.build_parser().parse_args(base + ["--print-prereg-hash"]))["prereg_hash"]
    h_on1 = p35.run_cl_eval(p35.build_parser().parse_args(base + ["--freeze-locked-slots", "--print-prereg-hash"]))["prereg_hash"]
    h_on2 = p35.run_cl_eval(p35.build_parser().parse_args(base + ["--freeze-locked-slots", "--print-prereg-hash"]))["prereg_hash"]
    assert h_on1 == h_on2 and h_on1 != h_off

    res = p35.run_cl_eval(p35.build_parser().parse_args(base + ["--freeze-locked-slots", "--allow-diag-over-cap"]))
    assert res["status"] == "COMPLETED"
    fls = res["freeze_locked_slots"]
    assert fls["enabled"] is True
    assert fls["policy"] == "dominant_task_slot_at_stage_end"
    assert len(fls["stage_events"]) == 3
    for st in ("T2", "T3"):
        chk = fls["stage_checks"][st]
        assert chk["all_bit_equal"] is True
        assert chk["max_abs_diff"] == 0.0
    for st in ("T1", "T2", "T3"):
        stage = res["training"]["stages"][st]
        skipped = stage["locked_slot_skipped_by_source"]
        slot1 = stage["locked_slot_skipped_slot1_by_source"]
        assert set(skipped) == {"task", "synth", "fw_replay", "prior"}
        for source_name, entry in skipped.items():
            assert len(entry["docs_by_slot"]) == 4
            assert len(entry["tokens_by_slot"]) == 4
            assert entry["docs"] == sum(entry["docs_by_slot"])
            assert entry["tokens"] == entry["docs"] * 32
            assert entry["tokens_by_slot"] == [
                v * 32 for v in entry["docs_by_slot"]
            ]
            assert slot1[source_name]["docs"] == entry["docs_by_slot"][1]
            assert slot1[source_name]["tokens"] == entry["tokens_by_slot"][1]
            routed = stage["router"]["source_routing"][source_name]
            for slot, count in enumerate(entry["docs_by_slot"]):
                assert count <= routed[slot]
                if slot not in stage["frozen_slots_before"]:
                    assert count == 0
        assert (
            fls["locked_slot_skipped_by_stage"][st]["by_source"] == skipped
        )
        assert (
            fls["locked_slot_skipped_by_stage"][st]["slot1_by_source"] == slot1
        )

    # Validation guards
    with pytest.raises(ValueError, match="B2_PROTO"):
        p35.run_cl_eval(p35.build_parser().parse_args([
            "--mode", "cl_eval", "--cl-arm", "B0", "--freeze-locked-slots", "--tiny-model",
        ]))
    with pytest.raises(ValueError, match="cl_eval"):
        p35.run_upcycle_or_cpt(p35.build_parser().parse_args([
            "--mode", "cpt", "--freeze-locked-slots", "--tiny-model",
        ]))


@requires_torch
def test_non_freeze_step1_locked_slots_bit_exact_and_t4_script_default():
    """Issue #19: step 1 with fresh AdamW (empty state) keeps locked slots bit-exact."""
    torch.manual_seed(19)
    model = pretrain.ArmModel(_tiny_cfg(n_layers=4, seed=19))
    stack = moe_experts.attach_adapter_moe(
        model,
        moe_experts.ExpertConfig(
            n_experts=4, max_experts=4, rank=4, alpha=8.0,
            routing="proto", proto_layer=2, sim_threshold=0.5,
            split_layer=2, seed=19,
        ),
    )
    expert_params = [p for p in stack.expert_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": expert_params, "lr": 1e-2, "weight_decay": 0.1}],
        betas=(0.9, 0.95),
    )
    assert all(opt.state.get(p) is None or len(opt.state.get(p)) == 0 for p in expert_params)
    locked = {0}
    snap_0 = stack.export_expert_state(0)
    snap_1 = stack.export_expert_state(1)

    opt.zero_grad(set_to_none=True)
    stack.router._proto_idx = torch.tensor([[0], [1]], dtype=torch.long)
    ids = torch.randint(0, 256, (2, 16))
    loss = model(ids).mean()
    loss.backward()

    # Non-freeze path: zero locked grads before clip_grad_norm_, then protect/step/restore.
    zeroed = stack.zero_locked_grads(locked)
    assert zeroed > 0
    for name, p in stack.named_parameters():
        if name.startswith("blocks.") and p.grad is not None:
            assert float(p.grad[0].abs().max().item()) == 0.0

    stack.protect_unselected(opt, selected={0, 1}, locked=locked)
    torch.nn.utils.clip_grad_norm_(expert_params, 1.0)
    opt.step()
    stack.restore_unselected(opt)

    after_0 = stack.export_expert_state(0)
    after_1 = stack.export_expert_state(1)
    for k in snap_0:
        assert torch.equal(snap_0[k], after_0[k]), f"locked slot 0 drifted on {k}"
    assert any(not torch.equal(snap_1[k], after_1[k]) for k in snap_1), "unlocked slot 1 must update"
    saw_nonzero_unlocked_moment = False
    for name, p in stack.named_parameters():
        if name.startswith("blocks."):
            st = opt.state[p]
            zeros = torch.zeros_like(st["exp_avg"][0])
            assert torch.equal(st["exp_avg"][0], zeros), f"step-1 exp_avg leaked on {name}"
            assert torch.equal(st["exp_avg_sq"][0], zeros), f"step-1 exp_avg_sq leaked on {name}"
            # LoRA B is zero-initialized, so step-1 grad_A == 0 while grad_B != 0.
            if "_B" in name:
                assert float(st["exp_avg"][1].abs().max().item()) > 0.0
                saw_nonzero_unlocked_moment = True
    assert saw_nonzero_unlocked_moment

    # Verify default T4 launcher passes --freeze-locked-slots and --allow-diag-over-cap to B2_COSINE_PROTO.
    script = (REPO_ROOT / "tools" / "phase35_t4_run.sh").read_text(encoding="utf-8")
    b2_block = script.split("core_v2 B2_COSINE_PROTO")[1].split("core_v1_cpt B0")[0]
    assert "--freeze-locked-slots" in b2_block
    assert "--allow-diag-over-cap" in b2_block


@requires_torch
def test_reserve_replay_slot_prevents_s2_and_rev_s0_collisions():
    """Verify --reserve-replay-slot prevents BOTH s2 and rev_s0 s1 freeze collisions."""
    # Contrast: exclude-replay-slots-from-freeze ALONE fails on rev_s0 T2 (returns None).
    rev_s0_t2_routing = {
        "task": [387, 2715, 0, 0],
        "fw_replay": [96, 1133, 0, 0],
        "synth": [0, 469, 0, 0],
        "prior": [0, 0, 0, 0],
    }
    assert (
        p35._resolve_stage_dominant_task_slot(
            rev_s0_t2_routing, excluded_slots=[0], exclude_replay_slots=True
        )
        is None
    )

    # Full simulation of BOTH task orders with reserve_replay_slot=1.
    def make_basis(d: int = 8):
        e = torch.eye(d, dtype=torch.float32)
        return {
            "T1": e[0],
            "T2": e[1],
            "T3": e[2],
            "fw_replay": e[3],
            "synth": (0.9 * e[3] + 0.1 * e[4]) / float(np.linalg.norm([0.9, 0.1])),
        }

    basis = make_basis(8)
    for order_name, order in (("s2", ("T1", "T2", "T3")), ("rev_s0", ("T3", "T2", "T1"))):
        rcfg = moe_router.RouterConfig(
            n_experts=4,
            top_k=1,
            mode="proto",
            sim_threshold=0.5,
            centroid_update="running_mean",
            claim_block=1,
            lock_at_stage_end=True,
            reserve_replay_slot=1,
            replay_sources=("fw_replay", "synth"),
        )
        router = moe_router.MoERouter(8, rcfg)
        frozen: set[int] = set()
        replay_skips = {"fw_replay": 0, "synth": 0}
        task_hits_on_s1 = 0
        for step_stage, task_name in enumerate(order):
            src_counts = {k: [0] * 4 for k in ("task", "fw_replay", "synth", "prior")}
            # Feed fw_replay FIRST (exact rev_s0 trigger at step 0), then synth, then task.
            seq = (
                [("fw_replay", basis["fw_replay"])] * 4
                + [("synth", basis["synth"])] * 4
                + [("task", basis[task_name])] * 8
            )
            for i, (src, vec) in enumerate(seq):
                idx = router.proto_assign(
                    vec.unsqueeze(0),
                    update=True,
                    stage=task_name,
                    step=step_stage * 100 + i,
                    source=[src],
                )
                slot = int(idx.item())
                src_counts[src][slot] += 1
                if src == "task" and slot == 1:
                    task_hits_on_s1 += 1
                if src in replay_skips and slot in frozen:
                    replay_skips[src] += 1
            router.end_stage(task_name)
            assert bool(router.proto_locked[1].item()) is False, f"{order_name}/{task_name} locked s1!"
            dom = p35._resolve_stage_dominant_task_slot(
                src_counts, excluded_slots=[1], exclude_replay_slots=True
            )
            assert dom is not None and dom != 1, f"{order_name}/{task_name} picked invalid dom={dom}"
            frozen.add(dom)
        assert 1 not in frozen, f"{order_name}: s1 must remain unfrozen, got {frozen}"
        assert task_hits_on_s1 == 0, f"{order_name}: task routed to reserved s1!"
        assert replay_skips == {"fw_replay": 0, "synth": 0}, f"{order_name}: skips={replay_skips}"


@requires_torch
def test_reserve_replay_slot_cli_end_to_end_and_prereg(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    base = [
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--data-dir", str(up_dir),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--out-dir", str(tmp_path / "out"),
        "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
        "--sim-threshold", "0.50",
        "--centroid-windows-per-file", "8", "--centroid-seed", "0",
        "--batch-size", "2", "--grad-accum", "1",
        "--steps-per-task", "2", "--max-steps", "6",
        "--max-eval-bytes", "80100",
        "--allow-diag-over-cap",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
        "--centered-l6-proto",
        "--freeze-locked-slots",
    ]
    h_base = p35.run_cl_eval(p35.build_parser().parse_args(base + ["--print-prereg-hash"]))["prereg_hash"]
    h_res = p35.run_cl_eval(p35.build_parser().parse_args(
        base + ["--reserve-replay-slot", "--exclude-replay-slots-from-freeze", "--print-prereg-hash"]
    ))["prereg_hash"]
    assert h_res != h_base

    bundle_dir = tmp_path / "replay_bundle"
    res = p35.run_cl_eval(p35.build_parser().parse_args(
        base + [
            "--reserve-replay-slot", "--exclude-replay-slots-from-freeze",
            "--expert-ranks", "4,4,4,4",
            "--save-adapter", "--save-adapter-dir", str(bundle_dir),
        ]
    ))
    saved_cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["reserve_replay_slot"] == 1
    assert saved_cfg["exclude_replay_slots_from_freeze"] is True
    assert saved_cfg["expert_ranks"] == [4, 4, 4, 4]
    assert saved_cfg["allow_diag_over_cap"] is True
    assert saved_cfg["adr0027_compliant"] is False
    fls = res["freeze_locked_slots"]
    assert fls["reserve_replay_slot"] == 1
    assert 1 not in fls["frozen_slots_final"]
    for st in ("T1", "T2", "T3"):
        stage = res["training"]["stages"][st]
        skipped = stage["locked_slot_skipped_by_source"]
        assert skipped["fw_replay"]["docs_by_slot"][1] == 0
        assert skipped["synth"]["docs_by_slot"][1] == 0
        assert stage["router"]["source_routing"]["task"][1] == 0
        assert 1 not in stage["router"]["proto"]["locked_slots"]
        assert stage["router"]["proto"]["replay_sources"] == ["fw_replay", "synth"]
    assert res["prereg"]["freeze_locked_slots_policy"] == "dominant_task_slot_excluding_replay"

    # upcycle/cpt reject cl_eval-only flags cleanly
    for bad_flag in (["--expert-ranks", "4,4,4,4"], ["--reserve-replay-slot"], ["--allow-diag-over-cap"], ["--exclude-replay-slots-from-freeze"]):
        with pytest.raises(ValueError, match="cl_eval"):
            p35.run_upcycle_or_cpt(p35.build_parser().parse_args([
                "--mode", "upcycle", "--tiny-model", *bad_flag,
            ]))
