"""Regression unit tests for issues #22, #23, #27, #28, and #29 (part)."""

from __future__ import annotations

import hashlib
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
from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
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
        substrate=sub, seq_len=32, batch_size=2, seed=seed, out_dir="runs/test_fix_22_23_27_28"
    )


def _make_tiny_stack(
    *,
    routing: str = "proto",
    n_experts: int = 4,
    rank: int = 4,
    alpha: float = 8.0,
    split_layer: int = 1,
    proto_layer: int = 1,
    sim_threshold: float = 0.5,
    seed: int = 0,
    n_layers: int = 4,
):
    model = cl_train.build_model(
        _tiny_cfg(n_layers=n_layers, seed=seed), device=torch.device("cpu")
    )
    cfg = moe_experts.ExpertConfig(
        n_experts=n_experts,
        max_experts=n_experts,
        rank=rank,
        alpha=alpha,
        top_k=1,
        routing=routing,
        proto_layer=proto_layer,
        sim_threshold=sim_threshold,
        centroid_update="running_mean",
        ema_mode="standard",
        claim_block=4,
        claim_block_mode="consecutive",
        lock_at_stage_end=True,
        seed=seed,
        split_layer=split_layer,
        use_shared_expert=False,
    )
    stack = moe_experts.attach_adapter_moe(model, cfg)
    return model, stack


def _seed_proto_bank(stack, seed: int = 17) -> None:
    g = torch.Generator().manual_seed(seed)
    n_experts = int(stack.router.proto_centroids.shape[0])
    dim = int(stack.router.proto_centroids.shape[1])
    vecs = torch.randn(n_experts, dim, generator=g)
    vecs = torch.nn.functional.normalize(vecs, dim=-1)
    with torch.no_grad():
        stack.router.proto_centroids.copy_(vecs)
        stack.router.proto_counts.fill_(2)
        stack.router.proto_filled.fill_(True)


def _refresh_manifest(bundle_dir: Path) -> None:
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.setdefault("files", {})
    for name in ("adapter.npz", "config.json"):
        path = bundle_dir / name
        files[name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": int(path.stat().st_size),
        }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _make_fake_upcycle_dir(tmp_path: Path) -> Path:
    d = tmp_path / "upcycle_data"
    d.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(p35.DEFAULT_UPCYCLE_FILES):
        text = f"topic_{idx} sample sentence alpha beta gamma delta.\n\n" * 60
        (d / name).write_text(text, encoding="utf-8")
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


# ---------------------------------------------------------------------------
# Issue #22: undersized blob / single-slice unpinned eval never emits MEASURED
# ---------------------------------------------------------------------------
@requires_torch
def test_issue22_undersized_blob_never_emits_measured_se_zero():
    model, stack = _make_tiny_stack(routing="proto", seed=3)
    _seed_proto_bank(stack)
    adapter = cl_eval.ArmLogprobs(model, block=64, device=torch.device("cpu"))
    tiny_blob = b"short-bytes"
    with pytest.raises(ValueError):
        p35._evaluate_unpinned_per_query(
            adapter,
            stack,
            model,
            data={"A": tiny_blob},
            set_name="T1_eval",
            expected_slot=0,
            n_experts=4,
            device=torch.device("cpu"),
            layer=1,
            prefix_len=8,
            n_slices=2,
            slice_bytes=16,
            max_eval_bytes=len(tiny_blob),
        )

    # A sequence with only 1 slice must be SKIPPED, never MEASURED with SE=0.0.
    one_slice = bytes((i * 7 + 3) % 256 for i in range(20))
    res = p35._evaluate_unpinned_per_query(
        adapter,
        stack,
        model,
        data={"A": [one_slice]},
        set_name="T1_eval",
        expected_slot=0,
        n_experts=4,
        device=torch.device("cpu"),
        layer=1,
        prefix_len=8,
        n_slices=2,
        slice_bytes=16,
        max_eval_bytes=1024,
    )
    assert res["status"] == "SKIPPED"
    assert res["reason"] == "insufficient_slices"
    assert res["n_units"] == 1

    # Multi-domain with only 1 slice per domain must also be SKIPPED (not MEASURED with SE=0.0).
    res_multi = p35._evaluate_unpinned_per_query(
        adapter,
        stack,
        model,
        data={"A": [one_slice], "B": [one_slice]},
        set_name="probes_eval",
        expected_slot=None,
        n_experts=4,
        device=torch.device("cpu"),
        layer=1,
        prefix_len=8,
        n_slices=2,
        slice_bytes=16,
        max_eval_bytes=1024,
    )
    assert res_multi["status"] == "SKIPPED"
    assert res_multi["reason"] == "insufficient_slices"
    assert res_multi["n_units"] == 2


# ---------------------------------------------------------------------------
# Issue #23: local base checkpoint SHA-256 always hashed & verified
# ---------------------------------------------------------------------------
def test_issue23_prereg_hashes_local_base_checkpoint_without_centered_l6(tmp_path: Path):
    ckpt = tmp_path / "base.npz"
    ckpt.write_bytes(b"first-version-bytes")
    parser = p35.build_parser()
    args = parser.parse_args(
        [
            "--mode", "cl_eval",
            "--cl-arm", "B2_PROTO",
            "--base-checkpoint", str(ckpt),
            "--out-dir", str(tmp_path / "out"),
        ]
    )
    assert not bool(getattr(args, "centered_l6_proto", False))
    p1 = p35._prereg_dict(args, mode="cl_eval:B2_PROTO")
    expected1 = hashlib.sha256(b"first-version-bytes").hexdigest()
    assert p1["base_checkpoint_sha256"] == expected1

    ckpt.write_bytes(b"mutated-version-bytes")
    p2 = p35._prereg_dict(args, mode="cl_eval:B2_PROTO")
    expected2 = hashlib.sha256(b"mutated-version-bytes").hexdigest()
    assert p2["base_checkpoint_sha256"] == expected2
    assert p1["base_checkpoint_sha256"] != p2["base_checkpoint_sha256"]


@requires_torch
def test_issue23_build_base_model_verify_sha_rejects_mismatch(tmp_path: Path):
    ckpt = tmp_path / "base.npz"
    cfg = _tiny_cfg(n_layers=2, seed=0)
    model = cl_train.build_model(cfg, device=torch.device("cpu"))
    p35.save_core_checkpoint(
        ckpt, model, tag="tiny-test", step=0, stream_pos=0, seed=0, extra_state={}
    )
    parser = p35.build_parser()
    args = parser.parse_args(
        [
            "--mode", "cl_eval",
            "--cl-arm", "JOINT",
            "--tiny-model",
            "--base-checkpoint", str(ckpt),
            "--out-dir", str(tmp_path / "out"),
        ]
    )
    bad_sha = "0" * 64
    with pytest.raises(hub.HubCorruptionError, match="sha256|SHA|mismatch"):
        p35._build_base_model(
            args,
            torch.device("cpu"),
            verify_sha=True,
            expected_sha256=bad_sha,
        )


# ---------------------------------------------------------------------------
# Issue #27: load_adapter_bundle validates semantic config fields
# ---------------------------------------------------------------------------
@requires_torch
def test_issue27_load_adapter_bundle_rejects_semantic_mismatches(tmp_path: Path):
    model, stack = _make_tiny_stack(
        routing="proto", rank=4, alpha=8.0, sim_threshold=0.5, seed=11
    )
    _seed_proto_bank(stack, seed=21)
    core_hash = moe_experts.compute_core_version_hash(model)
    bundle_dir = tmp_path / "bundle"
    p35.save_adapter_bundle(
        bundle_dir,
        model,
        stack,
        metadata={
            "arm": "B2_PROTO",
            "cl_arm": "B2_PROTO",
            "rank": 4,
            "alpha": 8.0,
            "split_layer": 1,
            "n_experts": 4,
            "max_experts": 4,
            "routing": "proto",
            "sim_threshold": 0.5,
            "resolved_sim_threshold": 0.5,
            "core_version_hash": core_hash,
            "prereg_hash": "prereg-ok",
        },
    )

    # Matching target with matching expected_config succeeds.
    m_ok, s_ok = _make_tiny_stack(
        routing="proto", rank=4, alpha=8.0, sim_threshold=0.5, seed=11
    )
    p35.load_adapter_bundle(
        bundle_dir,
        m_ok,
        s_ok,
        expected_config={"core_version_hash": core_hash, "arm": "B2_PROTO"},
    )

    # Mismatched alpha against live stack raises ValueError.
    m_bad_alpha, s_bad_alpha = _make_tiny_stack(
        routing="proto", rank=4, alpha=16.0, sim_threshold=0.5, seed=11
    )
    with pytest.raises(ValueError, match="alpha"):
        p35.load_adapter_bundle(bundle_dir, m_bad_alpha, s_bad_alpha)

    # Mismatched sim_threshold against live router raises ValueError.
    m_bad_sim, s_bad_sim = _make_tiny_stack(
        routing="proto", rank=4, alpha=8.0, sim_threshold=0.8, seed=11
    )
    with pytest.raises(ValueError, match="sim_threshold"):
        p35.load_adapter_bundle(bundle_dir, m_bad_sim, s_bad_sim)

    # Mismatched core_version_hash or arm via expected_config raises ValueError.
    with pytest.raises(ValueError, match="core_version_hash"):
        p35.load_adapter_bundle(
            bundle_dir,
            m_ok,
            s_ok,
            expected_config={"core_version_hash": "wrong-hash"},
        )
    with pytest.raises(ValueError, match="arm"):
        p35.load_adapter_bundle(
            bundle_dir,
            m_ok,
            s_ok,
            expected_config={"arm": "JOINT"},
        )

    # Older bundles missing newer optional fields remain loadable.
    old_bundle = tmp_path / "old_bundle"
    p35.save_adapter_bundle(old_bundle, model, stack, metadata={"core_version_hash": core_hash})
    cfg_path = old_bundle / "config.json"
    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
    for k in ("reserve_replay_slot", "expert_ranks", "resolved_sim_threshold"):
        cfg_obj.pop(k, None)
    cfg_path.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
    _refresh_manifest(old_bundle)
    p35.load_adapter_bundle(old_bundle, m_ok, s_ok)

    # Explicit null resolved_sim_threshold falls back to non-null sim_threshold.
    null_sim_bundle = tmp_path / "null_sim_bundle"
    p35.save_adapter_bundle(
        null_sim_bundle,
        model,
        stack,
        metadata={"core_version_hash": core_hash, "sim_threshold": 0.9},
    )
    ncfg_path = null_sim_bundle / "config.json"
    ncfg = json.loads(ncfg_path.read_text(encoding="utf-8"))
    ncfg["resolved_sim_threshold"] = None
    ncfg["rank"] = None
    ncfg_path.write_text(json.dumps(ncfg, indent=2) + "\n", encoding="utf-8")
    _refresh_manifest(null_sim_bundle)
    with pytest.raises(ValueError, match="sim_threshold"):
        p35.load_adapter_bundle(null_sim_bundle, m_ok, s_ok)


# ---------------------------------------------------------------------------
# Issue #28: truncated --max-steps order-free JOINT reports executed counts
# ---------------------------------------------------------------------------
@requires_torch
def test_issue28_order_free_joint_max_steps_reports_executed_counts(tmp_path: Path):
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    out_dir = tmp_path / "out_joint_trunc"
    parser = p35.build_parser()
    res = p35.run_cl_eval(
        parser.parse_args(
            [
                "--mode", "cl_eval",
                "--cl-arm", "JOINT",
                "--order-free-joint",
                "--tiny-model",
                "--device", "cpu",
                "--precision", "fp32",
                "--split-layer", "1",
                "--rank", "4",
                "--alpha", "8.0",
                "--batch-size", "2",
                "--grad-accum", "1",
                "--steps-per-task", "2",
                "--max-steps", "3",
                "--max-eval-bytes", "512",
                "--seed", "5",
                "--cl-data-dir", str(cl_dir),
                "--eval-dir", str(ev_dir),
                "--eval-shift-dir", str(ev_s_dir),
                "--out-dir", str(out_dir),
            ]
        )
    )
    assert res["status"] == "COMPLETED"
    assert res["training"]["global_step"] == 3
    si = res["stream_identity"]
    assert si["total_steps"] == 3
    assert si["planned_total_steps"] == 6
    assert si["total_slots"] == 6
    assert si["planned_total_slots"] == 12
    assert si["total_tokens"] == 6 * 32
    assert si["planned_total_tokens"] == 12 * 32
    assert sum(si["source_counts"].values()) == 6
    assert si["stage_counts"] == {"T1": 4, "T2": 2, "T3": 0}
    assert sum(si["stage_source_counts"]["T1"].values()) == 4
    assert sum(si["stage_source_counts"]["T2"].values()) == 2
    assert sum(si["stage_source_counts"]["T3"].values()) == 0
    assert res["order_free_joint"]["total_steps"] == 3
    assert res["order_free_joint"]["total_slots"] == 6
    assert res["order_free_joint"]["total_tokens"] == 6 * 32

    corpus = cl_data.load_corpus(cl_dir, verify_disjoint=True)
    expected_stream = cl_data.OrderFreeJointStream(
        corpus,
        steps_per_task=2,
        batch_size=2,
        grad_accum=1,
        seq_len=32,
        seed=5,
        replay_ratio=0.25,
        prior_replay_ratio=0.0,
        synth_ratio=cl_data.SYNTH_TRAIN_MIX,
    )
    assert si["source_counts"] == expected_stream.counts_for_steps(0, 3)


@requires_torch
def test_issue28_order_free_joint_skipped_step_uses_steps_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    out_dir = tmp_path / "out_joint_skip"
    orig_forward_loss = p35._forward_loss
    calls = {"n": 0}

    def _flaky_forward_loss(forward_model, inputs, targets, device, use_amp):
        calls["n"] += 1
        loss = orig_forward_loss(forward_model, inputs, targets, device, use_amp)
        if calls["n"] == 2:
            return loss * float("nan")
        return loss

    monkeypatch.setattr(p35, "_forward_loss", _flaky_forward_loss)
    parser = p35.build_parser()
    res = p35.run_cl_eval(
        parser.parse_args(
            [
                "--mode", "cl_eval",
                "--cl-arm", "JOINT",
                "--order-free-joint",
                "--tiny-model",
                "--device", "cpu",
                "--precision", "fp32",
                "--split-layer", "1",
                "--rank", "4",
                "--alpha", "8.0",
                "--batch-size", "2",
                "--grad-accum", "1",
                "--steps-per-task", "2",
                "--max-steps", "4",
                "--max-eval-bytes", "512",
                "--seed", "5",
                "--cl-data-dir", str(cl_dir),
                "--eval-dir", str(ev_dir),
                "--eval-shift-dir", str(ev_s_dir),
                "--out-dir", str(out_dir),
            ]
        )
    )
    assert res["status"] == "COMPLETED"
    si = res["stream_identity"]
    assert res["training"]["skipped_steps"] == 1
    assert sum(si["stage_counts"].values()) == si["total_slots"]
    for src in cl_data.SOURCE_ORDER:
        assert (
            sum(si["stage_source_counts"][t][src] for t in p35.TASK_ORDER)
            == si["source_counts"][src]
        )


# ---------------------------------------------------------------------------
# Issue #29 (part): UpcycleStream.batch_for_step bounds check
# ---------------------------------------------------------------------------
def test_issue29_part_upcycle_stream_batch_for_step_bounds(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    stream = p35.UpcycleStream(
        up_dir, seq_len=32, batch_size=2, grad_accum=2, steps=2, seed=0
    )
    # Valid steps succeed.
    stream.batch_for_step(0)
    stream.batch_for_step(1)
    # Negative and out-of-range steps raise IndexError.
    with pytest.raises(IndexError):
        stream.batch_for_step(-1)
    with pytest.raises(IndexError):
        stream.batch_for_step(2)
