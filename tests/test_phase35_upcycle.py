"""Comprehensive tests for Phase 3.5 Core-v2 LoRA-Upcycling and handoff."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
for _entry in (REPO_ROOT / "src", TOOLS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import run_phase35_upcycle as p35  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.moe import router as moe_router  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE",
)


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

    l8 = p35.compute_param_accounting(
        d_model=640, d_ff=1280, n_layers=12, split_layer=8, rank=16,
        k_pre=4, k_cl_active=3, k_total_slots=8, use_shared_expert=True,
    )
    assert l8["per_expert"] == 696_320
    assert l8["cl_allocated_within_15pct"] is True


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
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ])
    cl_res = p35.run_cl_eval(cl_args)
    assert cl_res["status"] == "COMPLETED"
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
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ])
    cpt_cl_res = p35.run_cl_eval(cpt_cl_args)
    assert cpt_cl_res["status"] == "COMPLETED"
