"""Unit tests for the adr0006 gap-to-joint features.

Covers:
  * exact JOINT parameter accounting and single-adapter freeze/optimizer wiring;
  * deterministic order-free joint stream parity and metadata;
  * dual file-majority + unpinned-per-query eval routing/logging;
  * compact adapter bundle save/load integrity and guarded HF upload.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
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

import run_phase35_upcycle as p35  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.eval import ce_ruler  # noqa: E402
from tmt3.moe import experts as moe_experts  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE",
)

EVAL_SETS = (
    "T1_eval",
    "T2_eval",
    "T3_eval",
    "fw_retain_eval",
    "probes_eval",
    "probes_eval_shift",
    "synth_fact_eval",
)


def _tiny_cfg(n_layers: int = 4, seed: int = 0):
    sub = dict(cl_train.TINY_SUBSTRATE)
    sub["n_layers"] = n_layers
    return cl_train.build_pretrain_config(
        substrate=sub, seq_len=32, batch_size=2, seed=seed, out_dir="runs/test_adr0006"
    )


def _make_fake_upcycle_dir(tmp_path: Path) -> Path:
    d = tmp_path / "upcycle_data"
    d.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(p35.DEFAULT_UPCYCLE_FILES):
        text = f"topic_{idx} sample sentence number {{i}} alpha beta gamma.\n\n" * 60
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


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        return {name: npz[name].copy() for name in npz.files}


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    np.savez(path, **arrays)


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


def _make_manual_bundle(bundle_dir: Path) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        bundle_dir / "adapter.npz",
        **{"moe.fake.weight": np.arange(6, dtype=np.float32)},
    )
    (bundle_dir / "config.json").write_text(
        json.dumps({"arm": "JOINT", "rank": 4}, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (bundle_dir / "manifest.json").write_text(
        json.dumps(
            {
                "files": {},
                "param_count": 6,
                "created_utc": "2026-12-26T00:00:00+00:00",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _refresh_manifest(bundle_dir)
    return bundle_dir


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
        split_layer=split_layer,
        use_shared_expert=False,
        seed=seed,
    )
    stack = moe_experts.attach_adapter_moe(model, cfg)
    return model, stack


def _router_tensor_snapshot(stack) -> dict[str, np.ndarray]:
    router = stack.router
    out: dict[str, np.ndarray] = {}
    for name in (
        "proto_centroids",
        "proto_counts",
        "proto_filled",
        "proto_locked",
        "proto_mean",
    ):
        if hasattr(router, name):
            out[name] = getattr(router, name).detach().cpu().numpy().copy()
    return out


def _seed_proto_bank(stack, *, seed: int = 123) -> None:
    with torch.no_grad():
        generator = torch.Generator().manual_seed(seed)
        centroids = torch.randn(4, 32, generator=generator)
        centroids = torch.nn.functional.normalize(centroids, dim=-1)
        stack.router.proto_centroids.copy_(centroids)
        stack.router.proto_counts.copy_(torch.tensor([1, 2, 3, 4], dtype=torch.long))
        stack.router.proto_filled.fill_(True)
        stack.router.proto_locked.zero_()
        stack.router.proto_probation.zero_()
        stack.router.proto_mean.zero_()


# ---------------------------------------------------------------------------
# Pure accounting / stream / helpers
# ---------------------------------------------------------------------------
def test_joint_param_accounting_exact_formula():
    out = p35.compute_joint_param_accounting(
        d_model=640,
        d_ff=1280,
        n_layers=12,
        split_layer=6,
        rank=64,
        alpha=256.0,
    )
    assert out["per_expert"] == 4_177_920
    assert out["trainable_adapter_params"] == 4_177_920
    assert out["router_params"] == 0
    assert out["router_trainable_params"] == 0
    assert out["n_experts"] == 1
    assert out["max_experts"] == 1
    assert out["routing"] == "oracle"
    assert out["use_shared_expert"] is False
    assert out["scale"] == pytest.approx(4.0)

    out16 = p35.compute_joint_param_accounting(
        d_model=640,
        d_ff=1280,
        n_layers=12,
        split_layer=6,
        rank=16,
        alpha=32.0,
    )
    assert out16["per_expert"] == 1_044_480
    assert out16["router_params"] == 0

    # The stand-alone accounting matches the exact per-expert count used by
    # compute_param_accounting.
    base = p35.compute_param_accounting(
        d_model=640,
        d_ff=1280,
        n_layers=12,
        split_layer=6,
        rank=16,
        k_pre=1,
        k_cl_active=1,
        k_total_slots=1,
    )
    assert base["per_expert"] == out16["per_expert"]


def test_order_free_joint_stream_parity_determinism_and_metadata(tmp_path: Path):
    cl_dir, _ev_dir, _ev_s_dir = _make_fake_cl_dirs(tmp_path)
    corpus = cl_data.load_corpus(cl_dir, verify_disjoint=True)
    kwargs = dict(
        steps_per_task=2,
        batch_size=2,
        grad_accum=2,
        seq_len=32,
        seed=7,
        replay_ratio=0.25,
        prior_replay_ratio=0.0,
        synth_ratio=cl_data.SYNTH_TRAIN_MIX,
    )
    stream = cl_data.OrderFreeJointStream(corpus, **kwargs)
    stream2 = cl_data.OrderFreeJointStream(corpus, **kwargs)
    sequential = [
        cl_data.StageStream(
            corpus,
            stage_index=stage_index,
            steps=2,
            batch_size=2,
            grad_accum=2,
            seq_len=32,
            seed=7,
            replay_ratio=0.25,
            prior_replay_ratio=0.0,
            synth_ratio=cl_data.SYNTH_TRAIN_MIX,
        )
        for stage_index in range(3)
    ]

    assert stream.total_steps == 6
    assert stream.slots_per_step == 4
    assert stream.total_slots == 24
    assert stream.total_tokens == 24 * 32
    expected_perm = np.random.default_rng(7 + 100003).permutation(24)
    assert np.array_equal(stream.perm, expected_perm)
    assert np.array_equal(stream.perm, stream2.perm)
    assert not np.array_equal(stream.perm, np.arange(24))

    expected_source: dict[str, int] = {name: 0 for name in cl_data.SOURCE_ORDER}
    expected_stage_source: dict[str, dict[str, int]] = {}
    expected_stage_counts: dict[str, int] = {}
    for index, stage in enumerate(sequential):
        task = cl_data.TASK_NAMES[index]
        expected_stage_source[task] = {
            name: int(stage.source_counts[name]) for name in cl_data.SOURCE_ORDER
        }
        expected_stage_counts[task] = int(stage.choices.size)
        for name in cl_data.SOURCE_ORDER:
            expected_source[name] += int(stage.source_counts[name])
    assert stream.source_counts() == expected_source
    assert stream.stage_counts() == expected_stage_counts
    assert stream.stage_source_counts() == expected_stage_source

    # Every global slot is exactly one sequential window, keyed by perm[slot].
    seq_windows = [
        stage.window_for_slot(slot)
        for stage in sequential
        for slot in range(int(stage.choices.size))
    ]
    for slot in range(stream.total_slots):
        original = int(stream.perm[slot])
        assert np.array_equal(stream.window_for_slot(slot), seq_windows[original])
        inputs, targets = stream.batch_for_step(slot // 4)
        offset = slot % 4
        assert np.array_equal(inputs[offset], seq_windows[original][:32])
        assert np.array_equal(targets[offset], seq_windows[original][1:])
        stage_index, local_slot = stream.raw_slot(slot)
        assert stage_index * stream.stage_slots + local_slot == original

    for step in range(stream.total_steps):
        choices = stream.choices_for_step(step)
        base = step * stream.slots_per_step
        assert np.array_equal(choices, stream._choices[base : base + 4])
        assert np.array_equal(
            choices,
            np.array(
                [
                    sequential[int(stream.perm[slot]) // stream.stage_slots]
                    .choices[int(stream.perm[slot]) % stream.stage_slots]
                    for slot in range(base, base + 4)
                ]
            ),
        )
    assert stream.counts_for_steps(0, 3) == {
        name: stream.counts_for_steps(0, 6)[name] - stream.counts_for_steps(3, 6)[name]
        for name in cl_data.SOURCE_ORDER
    }

    metadata = stream.slot_metadata(0, stream.total_slots)
    assert len(metadata) == stream.total_slots
    for item in metadata:
        stage_index, local_slot = stream.raw_slot(item["slot"])
        assert item["original_slot"] == int(stream.perm[item["slot"]])
        assert item["stage_index"] == stage_index
        assert item["stage"] == cl_data.TASK_NAMES[stage_index]
        assert item["local_slot"] == local_slot
        assert item["source"] == cl_data.SOURCE_ORDER[item["source_index"]]
        assert item["window_len"] == 33

    identity = stream.identity()
    assert identity["kind"] == "order_free_joint"
    assert identity["perm_seed"] == 7 + 100003
    assert identity["source_counts"] == expected_source
    assert identity["stage_counts"] == expected_stage_counts
    assert identity["stage_source_counts"] == expected_stage_source
    assert identity["total_steps"] == 6
    assert identity["total_slots"] == 24
    assert identity["total_tokens"] == 24 * 32
    assert identity["seq_len"] == 32
    assert identity["batch_size"] == 2
    assert identity["grad_accum"] == 2
    assert identity["replay_ratio"] == pytest.approx(0.25)
    assert identity["prior_replay_ratio"] == pytest.approx(0.0)
    assert identity["synth_ratio"] == pytest.approx(cl_data.SYNTH_TRAIN_MIX)

    # Zero-step edge case succeeds with empty plans.
    empty = cl_data.OrderFreeJointStream(corpus, **{**kwargs, "steps_per_task": 0})
    assert empty.total_slots == 0 and empty.total_steps == 0
    assert all(v == 0 for v in empty.source_counts().values())
    with pytest.raises(IndexError):
        empty.batch_for_step(0)


def test_unpinned_empty_routing_and_derived_helpers():
    failed = p35._unpinned_empty_result("FAILED", n_experts=4, reason="boom")
    skipped = p35._unpinned_empty_result("SKIPPED", n_experts=4, reason="missing")
    for entry in (failed, skipped):
        assert entry["mode"] == "unpinned_per_query"
        assert entry["bpb"] is None and entry["se_bpb"] is None
        assert entry["nats_per_byte"] is None and entry["se"] is None
        assert entry["n_units"] == 0 and entry["n_bytes"] == 0
        assert entry["slot_counts"] == [0, 0, 0, 0]
        assert entry["slot_confusion"] == {"0": 0, "1": 0, "2": 0, "3": 0}
        assert entry["dominant_slot"] is None
        assert entry["purity"] == 0.0
        assert entry["expected_slot"] is None
        assert entry["routing_accuracy"] is None
        assert entry["per_query"] == []
        assert entry["reason"]
    assert failed["status"] == "FAILED"
    assert skipped["status"] == "SKIPPED"
    assert "reason" not in p35._unpinned_empty_result("FAILED", n_experts=3)

    mixed = p35._unpinned_routing_fields([0, 0, 2], [0, 0, 0], 4)
    assert mixed["slot_counts"] == [2, 0, 1, 0]
    assert mixed["slot_confusion"] == {"0": 2, "1": 0, "2": 1, "3": 0}
    assert mixed["dominant_slot"] == 0
    assert mixed["purity"] == pytest.approx(2.0 / 3.0)
    assert mixed["expected_slot"] == 0
    assert mixed["routing_accuracy"] == pytest.approx(2.0 / 3.0)

    distinct = p35._unpinned_routing_fields([1, 2], [1, 2], 4)
    assert distinct["expected_slot"] is None
    assert distinct["routing_accuracy"] == pytest.approx(1.0)
    none = p35._unpinned_routing_fields([], [], 4)
    assert none["dominant_slot"] is None
    assert none["purity"] == 0.0
    assert none["expected_slot"] is None
    assert none["routing_accuracy"] is None

    def point(values: dict[str, object]):
        unpinned: dict[str, object] = {}
        for name in EVAL_SETS:
            if name not in values:
                continue
            value = values[name]
            if value is None:
                unpinned[name] = {
                    "status": "FAILED",
                    "bpb": None,
                    "slot_confusion": None,
                    "routing_accuracy": None,
                    "dominant_slot": None,
                    "purity": None,
                }
            else:
                unpinned[name] = {
                    "status": "MEASURED",
                    "bpb": float(value),
                    "slot_confusion": {"0": 2, "1": 0, "2": 0, "3": 0},
                    "routing_accuracy": 1.0,
                    "dominant_slot": 0,
                    "purity": 1.0,
                }
        return {"unpinned_per_query": unpinned}

    eval_points = {
        "after_T1": point({"T1_eval": 1.0}),
        "after_T2": point({"T1_eval": 1.2, "T2_eval": 1.5}),
        "after_T3": point(
            {
                "T1_eval": 1.1,
                "T2_eval": 1.3,
                "T3_eval": 1.8,
                "fw_retain_eval": 1.4,
                "probes_eval": 1.6,
                "probes_eval_shift": 1.7,
                "synth_fact_eval": 1.9,
            }
        ),
    }
    derived = {
        "BWT": 0.4,
        "RETAIN": {"T1": 0.2, "T2": 0.6, "T3": 0.7},
    }
    p35._add_unpinned_derived(derived, eval_points)
    out = derived["unpinned_per_query"]
    # Per-task BWT mirrors primary definitions (after_T3 - after_Ti); T3 is 0.
    expected_task = {"T1": 0.1, "T2": -0.2, "T3": 0.0}
    assert out["per_task_BWT_unpinned"] == pytest.approx(expected_task)
    assert out["BWT_unpinned"] == pytest.approx(np.mean(list(expected_task.values())))
    assert out["BWT_majority"] == pytest.approx(0.4)
    assert out["delta_pinning"] == pytest.approx(
        float(np.mean(list(expected_task.values()))) - 0.4
    )
    assert out["per_task_delta_pinning"] == pytest.approx(
        {
            "T1": expected_task["T1"] - 0.2,
            "T2": expected_task["T2"] - 0.6,
            "T3": expected_task["T3"] - 0.7,
        }
    )
    routing = out["routing_summary_after_T3"]
    assert set(routing) == set(EVAL_SETS)
    assert routing["T1_eval"]["dominant_slot"] == 0
    assert routing["T1_eval"]["routing_accuracy"] == pytest.approx(1.0)
    assert routing["T1_eval"]["slot_confusion"] == {"0": 2, "1": 0, "2": 0, "3": 0}
    assert routing["probes_eval"]["purity"] == pytest.approx(1.0)
    assert p35._unpinned_bpb(eval_points, "after_T1", "T1_eval") == pytest.approx(1.0)
    assert p35._unpinned_bpb(eval_points, "after_T1", "T2_eval") is None

    # Missing majority BWT yields no delta rather than a spurious number.
    derived2 = {"BWT": None, "RETAIN": {}}
    p35._add_unpinned_derived(derived2, eval_points)
    assert derived2["unpinned_per_query"]["delta_pinning"] is None
    assert derived2["unpinned_per_query"]["BWT_unpinned"] == pytest.approx(
        float(np.mean(list(expected_task.values())))
    )


# ---------------------------------------------------------------------------
# CLI validation / prereg / HF upload guards (no torch required)
# ---------------------------------------------------------------------------
def test_joint_cli_validation_and_prereg(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    parser = p35.build_parser()

    parsed = parser.parse_args(["--mode", "cl_eval", "--cl-arm", "JOINT", "--order-free-joint"])
    assert parsed.cl_arm == "JOINT" and parsed.order_free_joint is True
    assert parsed.save_adapter is False
    assert parsed.save_adapter_dir is None
    assert parsed.hf_upload_repo is None and parsed.hf_upload_prefix is None

    base = [
        "--mode", "cl_eval", "--cl-arm", "JOINT",
        "--data-dir", str(up_dir),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--seed", "5", "--steps-per-task", "1", "--tiny-model",
    ]
    seq = p35.run_cl_eval(parser.parse_args(base + ["--print-prereg-hash"]))
    assert seq["mode"] == "cl_eval" and seq["cl_arm"] == "JOINT"
    assert "order_free_joint" not in seq["prereg"]
    h_seq = seq["prereg_hash"]
    assert len(h_seq) == 64

    of_args = parser.parse_args(base + ["--order-free-joint", "--print-prereg-hash"])
    of1 = p35.run_cl_eval(of_args)
    of2 = p35.run_cl_eval(of_args)
    assert of1["prereg_hash"] == of2["prereg_hash"] != h_seq
    assert of1["prereg"]["order_free_joint"] is True
    assert of1["prereg"]["order_free_joint_perm_seed"] == 5 + 100003
    dry = p35.run_cl_eval(parser.parse_args(base + ["--order-free-joint", "--dry-run"]))
    assert dry["prereg_hash"] == of1["prereg_hash"]
    assert dry["cl_arm"] == "JOINT"

    def cl_error(argv: list[str], match: str):
        with pytest.raises(ValueError, match=match):
            p35.run_cl_eval(parser.parse_args(argv))

    joint_min = ["--mode", "cl_eval", "--cl-arm", "JOINT", "--tiny-model"]
    cl_error(
        ["--mode", "cl_eval", "--cl-arm", "B0", "--order-free-joint", "--tiny-model"],
        "requires --cl-arm JOINT",
    )
    cl_error(joint_min + ["--freeze-locked-slots"], "freeze-locked-slots")
    cl_error(
        joint_min + ["--order-free-joint", "--freeze-locked-slots"],
        "freeze-locked-slots",
    )
    cl_error(
        ["--mode", "cl_eval", "--cl-arm", "B0", "--freeze-locked-slots", "--tiny-model"],
        "B2_PROTO",
    )
    cl_error(joint_min + ["--centered-l6-proto"], "B2_PROTO")
    cl_error(
        ["--mode", "cl_eval", "--cl-arm", "B0", "--centered-l6-proto", "--tiny-model"],
        "B2_PROTO",
    )
    cl_error(
        [
            "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
            "--proto-mean-source", "cl_train", "--tiny-model",
        ],
        "centered-l6-proto",
    )

    for mode in ("upcycle", "cpt"):
        with pytest.raises(ValueError, match="requires --mode cl_eval --cl-arm JOINT"):
            p35.run_upcycle_or_cpt(
                parser.parse_args(["--mode", mode, "--order-free-joint", "--tiny-model"])
            )
        with pytest.raises(ValueError, match="B2_PROTO"):
            p35.run_upcycle_or_cpt(
                parser.parse_args(["--mode", mode, "--centered-l6-proto", "--tiny-model"])
            )
    with pytest.raises(ValueError, match="cl_train"):
        p35.run_upcycle_or_cpt(
            parser.parse_args(
                [
                    "--mode", "cpt", "--proto-mean-source", "cl_train",
                    "--centered-l6-proto", "--tiny-model",
                ]
            )
        )
    with pytest.raises(ValueError, match="freeze-locked-slots"):
        p35.run_upcycle_or_cpt(
            parser.parse_args(["--mode", "cpt", "--freeze-locked-slots", "--tiny-model"])
        )

    # Adapter bundle / HF upload CLI guards.
    cl_error(
        joint_min + [
            "--hf-upload-repo", "someone/repo",
            "--hf-upload-prefix", "adr0006_gap_to_joint/x",
        ],
        "save-adapter",
    )
    cl_error(
        joint_min + ["--save-adapter", "--hf-upload-repo", "someone/repo"],
        "both",
    )
    cl_error(
        joint_min + [
            "--save-adapter", "--hf-upload-prefix", "adr0006_gap_to_joint/x",
        ],
        "both",
    )
    cl_error(
        joint_min + [
            "--save-adapter",
            "--hf-upload-repo", "bakali1/tmt3-check-points",
            "--hf-upload-prefix", "adr0006_gap_to_joint/x",
        ],
        "forbidden repo",
    )
    cl_error(
        joint_min + [
            "--save-adapter", "--hf-upload-repo", "someone/repo",
            "--hf-upload-prefix", "wrong-root/x",
        ],
        "must start with",
    )
    cl_error(
        joint_min + [
            "--save-adapter", "--hf-upload-repo", "someone/repo",
            "--hf-upload-prefix", "adr0006_gap_to_joint/../escape",
        ],
        r"\.\.",
    )

    unused_bundle = tmp_path / "unused_bundle"
    dry_ok = p35.run_cl_eval(
        parser.parse_args(
            base
            + [
                "--save-adapter",
                "--save-adapter-dir", str(unused_bundle),
                "--hf-upload-repo", "someone/repo",
                "--hf-upload-prefix", "adr0006_gap_to_joint/dry",
                "--dry-run",
            ]
        )
    )
    assert dry_ok["prereg_hash"] == h_seq
    assert not unused_bundle.exists()


def test_hf_upload_guards_and_fake_api_summary(tmp_path: Path, monkeypatch):
    assert p35._validate_hf_upload_target(
        "someone/repo", "adr0006_gap_to_joint/run1/"
    ) == ("someone/repo", "adr0006_gap_to_joint/run1")
    for repo, prefix, match in (
        ("bakali1/tmt3-check-points", "adr0006_gap_to_joint/x", "forbidden repo"),
        ("Bakali1/TMT3-Check-Points", "adr0006_gap_to_joint/x", "forbidden repo"),
        ("someone/repo", "other/x", "must start with"),
        ("someone/repo", "adr0006_gap_to_joint", "must start with"),
        ("someone/repo", "adr0006_gap_to_joint/../x", r"\.\."),
        ("someone/repo", "adr0006_gap_to_joint/a/../b", r"\.\."),
        ("", "adr0006_gap_to_joint/x", "non-empty repo_id"),
        ("someone/repo", "", "non-empty prefix"),
    ):
        with pytest.raises(ValueError, match=match):
            p35._validate_hf_upload_target(repo, prefix)

    # Guards must fire before huggingface_hub is imported.
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ValueError, match="forbidden repo"):
        p35.upload_adapter_bundle_to_hf(
            tmp_path / "missing",
            repo_id="bakali1/tmt3-check-points",
            prefix="adr0006_gap_to_joint/x",
        )
    with pytest.raises(ValueError, match="must start with"):
        p35.upload_adapter_bundle_to_hf(
            tmp_path / "missing", repo_id="someone/repo", prefix="bad/x"
        )
    with pytest.raises(FileNotFoundError):
        p35.upload_adapter_bundle_to_hf(
            tmp_path / "missing",
            repo_id="someone/repo",
            prefix="adr0006_gap_to_joint/x",
        )

    bundle = _make_manual_bundle(tmp_path / "bundle")
    calls: list[dict[str, object]] = []

    class _FakeHfApi:
        def upload_file(self, **kwargs):
            calls.append(dict(kwargs))
            return {"revision": "abc123", "order": len(calls)}

    fake_module = types.ModuleType("huggingface_hub")
    fake_module.HfApi = _FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)
    result = p35.upload_adapter_bundle_to_hf(
        bundle, repo_id="someone/repo", prefix="adr0006_gap_to_joint/run1/"
    )
    assert result["status"] == "UPLOADED"
    assert result["repo_id"] == "someone/repo"
    assert result["prefix"] == "adr0006_gap_to_joint/run1"
    assert result["num_files"] == 3
    assert [entry["name"] for entry in result["uploaded"]] == list(
        p35.ADAPTER_BUNDLE_FILES
    )
    assert len(calls) == 3
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for call, entry in zip(calls, result["uploaded"]):
        name = str(entry["name"])
        assert call["repo_id"] == "someone/repo"
        assert call["path_in_repo"] == f"adr0006_gap_to_joint/run1/{name}"
        assert call["path_or_fileobj"] == str(bundle / name)
        path = bundle / name
        assert entry["bytes"] == int(path.stat().st_size)
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        if name != "manifest.json":
            assert entry["sha256"] == manifest["files"][name]["sha256"]
            assert entry["bytes"] == manifest["files"][name]["bytes"]
    assert result["total_bytes"] == sum(
        int((bundle / name).stat().st_size) for name in p35.ADAPTER_BUNDLE_FILES
    )
    json.dumps(result)  # summary must be JSON-serializable

    # Tampered bundle is rejected before HF import/upload.
    tampered = tmp_path / "tampered_bundle"
    shutil.copytree(bundle, tampered)
    with (tampered / "adapter.npz").open("ab") as handle:
        handle.write(b"\0")
    calls.clear()
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ValueError, match="mismatch"):
        p35.upload_adapter_bundle_to_hf(
            tampered, repo_id="someone/repo", prefix="adr0006_gap_to_joint/run1"
        )
    assert calls == []


# ---------------------------------------------------------------------------
# Torch-dependent model/stack tests
# ---------------------------------------------------------------------------
@requires_torch
def test_unpinned_per_query_causal_routing_and_read_only_restore():
    model, stack = _make_tiny_stack(routing="proto", seed=3)
    _seed_proto_bank(stack)
    adapter = cl_eval.ArmLogprobs(model, block=64, device=torch.device("cpu"))
    device = torch.device("cpu")
    before = _router_tensor_snapshot(stack)
    prev_idx = torch.tensor([[3]], dtype=torch.long)
    stack.router._proto_idx = prev_idx
    model.train()

    blob = bytes((i * 7 + 3) % 256 for i in range(80))
    kwargs = dict(
        set_name="T1_eval",
        expected_slot=1,
        n_experts=4,
        device=device,
        layer=1,
        prefix_len=8,
        n_slices=2,
        slice_bytes=16,
        max_eval_bytes=len(blob),
    )
    result = p35._evaluate_unpinned_per_query(
        adapter, stack, model, data={"A": blob}, **kwargs
    )
    assert result["status"] == "MEASURED"
    assert result["mode"] == "unpinned_per_query"
    assert result["n_units"] == 2 and result["n_bytes"] == 32
    assert len(result["per_query"]) == 2
    assert result["expected_slot"] == 1
    assert result["slot_counts"] == [sum(1 for r in result["per_query"] if r["slot"] == s) for s in range(4)]
    assert sum(result["slot_counts"]) == result["n_units"]
    assert result["dominant_slot"] in range(4)
    assert result["purity"] == pytest.approx(max(result["slot_counts"]) / 2.0)
    assert 0.0 <= result["routing_accuracy"] <= 1.0
    assert math.isfinite(result["bpb"]) and result["bpb"] > 0.0
    assert result["se_bpb"] >= 0.0
    assert result["bpb"] == pytest.approx(cl_eval.bpb_from_nats(result["nats_per_byte"]))
    for record in result["per_query"]:
        assert record["n_bytes"] == 16
        assert record["expected_slot"] == 1
        assert record["nats_per_byte"] > 0.0

    # Restoration and no proto-buffer mutation on success.
    assert stack.router._proto_idx is prev_idx
    assert model.training is True
    after = _router_tensor_snapshot(stack)
    for name, values in before.items():
        assert np.array_equal(after[name], values), name

    # Perturbing bytes after prefix_len in slice 0 must not change its routed
    # slot (and must not affect slice 1's routing/NLL).
    mutated = bytearray(blob)
    for idx in range(8, 17):
        mutated[idx] = (mutated[idx] + 93) % 256
    mutated_result = p35._evaluate_unpinned_per_query(
        adapter, stack, model, data={"A": bytes(mutated)}, **kwargs
    )
    assert mutated_result["per_query"][0]["slot"] == result["per_query"][0]["slot"]
    assert mutated_result["per_query"][1]["slot"] == result["per_query"][1]["slot"]
    assert mutated_result["per_query"][1]["nats_per_byte"] == pytest.approx(
        result["per_query"][1]["nats_per_byte"]
    )

    # Adding another domain/query must not alter the first domain's per-slice
    # routing or CE.
    other = bytes((i * 11 + 5) % 256 for i in range(80))
    combined = p35._evaluate_unpinned_per_query(
        adapter, stack, model, data={"A": blob, "B": other}, **kwargs
    )
    recs_a = [r for r in combined["per_query"] if r["domain"] == "A"]
    assert len(recs_a) == 2
    for original, again in zip(result["per_query"], recs_a):
        assert original["slot"] == again["slot"]
        assert original["nats_per_byte"] == pytest.approx(again["nats_per_byte"])
    assert stack.router._proto_idx is prev_idx

    # Synthetic-query gold bytes never influence the routed slot; independent
    # queries also leave the first query's slot and score unchanged.
    q1 = cl_data.SynthQuery(
        qid="q1", fid="f1", kind="exact_span",
        prompt="capital?", gold="Blorp", domain="T1",
    )
    q2 = cl_data.SynthQuery(
        qid="q2", fid="f1", kind="exact_span",
        prompt="capital?", gold="ZorpXYZ", domain="T1",
    )
    q3 = cl_data.SynthQuery(
        qid="q3", fid="f2", kind="exact_span",
        prompt="river?", gold="Delta", domain="T2",
    )
    synth_kw = dict(
        set_name="synth_fact_eval",
        cards={},
        n_experts=4,
        device=device,
        layer=1,
        prefix_len=8,
    )
    r1 = p35._evaluate_unpinned_per_query(adapter, stack, model, queries=[q1], **synth_kw)
    r2 = p35._evaluate_unpinned_per_query(adapter, stack, model, queries=[q2], **synth_kw)
    r3 = p35._evaluate_unpinned_per_query(
        adapter, stack, model, queries=[q1, q3], **synth_kw
    )
    assert r1["status"] == r2["status"] == r3["status"] == "MEASURED"
    assert r1["n_units"] == 1 and r1["per_query"][0]["n_bytes"] == len("Blorp")
    assert r1["per_query"][0]["slot"] == r2["per_query"][0]["slot"]
    assert r3["n_units"] == 2
    assert r3["per_query"][0]["slot"] == r1["per_query"][0]["slot"]
    assert r3["per_query"][0]["nats_per_byte"] == pytest.approx(
        r1["per_query"][0]["nats_per_byte"]
    )
    assert stack.router._proto_idx is prev_idx
    assert model.training is True
    after = _router_tensor_snapshot(stack)
    for name, values in before.items():
        assert np.array_equal(after[name], values), name

    # Exceptions during scoring still restore _proto_idx, training mode and
    # leave the proto bank untouched.
    def _boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    original_slice_ce = p35.ce_ruler._slice_ce
    p35.ce_ruler._slice_ce = _boom
    try:
        with pytest.raises(RuntimeError, match="boom"):
            p35._evaluate_unpinned_per_query(
                adapter, stack, model, data={"A": blob}, **kwargs
            )
    finally:
        p35.ce_ruler._slice_ce = original_slice_ce
    assert stack.router._proto_idx is prev_idx
    assert model.training is True
    after = _router_tensor_snapshot(stack)
    for name, values in before.items():
        assert np.array_equal(after[name], values), name


@requires_torch
def test_v3_majority_and_unpinned_cpu_routing_use_all_sixteen_slices(monkeypatch):
    model, stack = _make_tiny_stack(routing="proto", seed=23)
    _seed_proto_bank(stack, seed=31)
    device = torch.device("cpu")
    raw = bytes((i * 19 + 7) % 256 for i in range(ce_ruler.min_disjoint_bytes(16, 20_000)))

    # Majority routing samples the whole large synthetic domain on CPU.
    majority = p35._majority_slot_for_blob(
        stack, model, raw, device=device, layer=1, seq_len=32, max_windows=16
    )
    assert majority in range(4)
    corpus = types.SimpleNamespace(
        task_eval_bytes=lambda _task: raw,
        fw_retain_bytes=raw,
        synth_eval_cards={},
    )
    routing = p35._record_proto_eval_routing(
        stack,
        model,
        corpus,
        types.SimpleNamespace(
            eval_dir_path="/path/that/does/not/exist",
            eval_shift_dir_path="/path/that/also/does/not/exist",
            max_eval_bytes=len(raw),
        ),
        device,
        layer=1,
        seq_len=32,
        max_windows=16,
    )
    assert sum(routing["T1_eval"]["counts"]) == 16
    assert routing["T1_eval"]["dominant_slot"] in range(4)

    # Keep the smoke focused on CE v3 slicing/routing/counts; route decisions
    # and restoration still run through the real CPU model and proto router.
    monkeypatch.setattr(p35.ce_ruler, "_slice_ce", lambda _adapter, _domain, data: len(data) / 1000.0)
    result = p35._evaluate_unpinned_per_query(
        adapter=object(), stack=stack, model=model,
        data={"synthetic": raw},
        set_name="synthetic_eval",
        device=device,
        layer=1,
        prefix_len=32,
        n_experts=4,
        max_eval_bytes=len(raw),
        n_slices=16,
        slice_bytes=20_000,
        ruler_version=3,
    )
    assert result["status"] == "MEASURED"
    assert result["ce_ruler_version"] == 3
    assert result["n_slices_per_domain"] == 16
    assert result["n_units"] == 16
    assert len(result["per_query"]) == 16
    assert sum(result["slot_counts"]) == 16

    for blob, train in ((b"x" * len(raw), None), (raw, raw[-40_001:-20_000])):
        with pytest.raises(ce_ruler.OverlapError):
            p35._evaluate_unpinned_per_query(
                adapter=object(), stack=stack, model=model, data={"synthetic": blob},
                train_data=train, max_eval_bytes=len(raw), device=device,
                n_slices=16, ruler_version=3,
            )

    with pytest.raises(ce_ruler.OverlapError, match="identical"):
        p35._evaluate_unpinned_per_query(
            adapter=object(), stack=stack, model=model,
            data={"synthetic": [b"x" * 20_001] * 16},
            device=device, n_slices=16, ruler_version=3,
        )

    with pytest.raises(ValueError, match="exactly 16"):
        p35._evaluate_unpinned_per_query(
            adapter=object(), stack=stack, model=model,
            data={"synthetic": [b"x" * 20_001] * 15},
            set_name="synthetic_eval",
            device=device,
            layer=1,
            prefix_len=32,
            n_experts=4,
            n_slices=16,
            slice_bytes=20_000,
            ruler_version=3,
        )



@requires_torch
def test_adapter_bundle_roundtrip_atomic_tamper_rejection_and_mean_clearing(tmp_path: Path):
    model, stack = _make_tiny_stack(routing="proto", seed=11, split_layer=1)
    with torch.no_grad():
        generator = torch.Generator().manual_seed(5)
        for name, param in model.named_parameters():
            if name.startswith("moe."):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.05)
        _seed_proto_bank(stack, seed=21)
        stack.router.proto_locked.copy_(torch.tensor([True, False, True, False]))
        stack.router.proto_probation.copy_(torch.tensor([3, 0, 1, 0], dtype=torch.long))
        stack.set_proto_mean(torch.linspace(-0.5, 0.5, 32))
    metadata = {
        "arm": "B2_PROTO",
        "cl_arm": "B2_PROTO",
        "order_free_joint": False,
        "rank": 4,
        "alpha": 8.0,
        "split_layer": 1,
        "n_experts": 4,
        "max_experts": 4,
        "routing": "proto",
        "sim_threshold": 0.5,
        "resolved_sim_threshold": 0.5,
        "centered_l6_proto": True,
        "freeze_locked_slots": False,
        "locked_pretrain_slots": [],
        "frozen_slots_final": [],
        "core_version_hash": "core-hash-test",
        "seed": 11,
        "prereg_hash": "prereg-test",
        "git_sha": "git-test",
    }
    bundle_dir = tmp_path / "bundle_centered"
    saved = p35.save_adapter_bundle(bundle_dir, model, stack, metadata=metadata)
    for name in p35.ADAPTER_BUNDLE_FILES:
        assert (bundle_dir / name).is_file()
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    for key, value in metadata.items():
        assert config[key] == value, key
    assert manifest["param_count"] == saved["param_count"]
    assert "created_utc" in manifest
    assert set(manifest["files"]) == {"adapter.npz", "config.json"}
    for name in ("adapter.npz", "config.json"):
        path = bundle_dir / name
        assert manifest["files"][name]["sha256"] == hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        assert manifest["files"][name]["bytes"] == path.stat().st_size
    arrays = _read_npz(bundle_dir / "adapter.npz")
    expected_param_names = {
        name for name, _ in model.named_parameters() if name.startswith("moe.")
    }
    expected_buffer_names = {
        f"moe.router.{name}" for name in p35._ADAPTER_BUNDLE_PROTO_BUFFERS
    }
    assert "moe.router.proto_probation" not in arrays
    assert "moe.router.proto_mean" in arrays
    assert set(arrays) == expected_param_names | expected_buffer_names | {
        "moe.router.proto_mean"
    }
    expected_param_count = sum(
        int(param.numel())
        for name, param in model.named_parameters()
        if name.startswith("moe.")
    )
    assert saved["param_count"] == expected_param_count

    # Load into a fresh stack; every tensor is restored in place (data_ptr
    # stable), including the optional non-zero proto_mean.
    model2, stack2 = _make_tiny_stack(routing="proto", seed=12, split_layer=1)
    with torch.no_grad():
        for name, param in model2.named_parameters():
            if name.startswith("moe."):
                param.add_(0.25)
        stack2.router.proto_mean.fill_(0.75)
        stack2.router.proto_probation.fill_(9)
    param_ptrs = {
        name: int(param.data_ptr())
        for name, param in model2.named_parameters()
        if name.startswith("moe.")
    }
    buffer_ptrs = {
        name: int(getattr(stack2.router, name).data_ptr())
        for name in (*p35._ADAPTER_BUNDLE_PROTO_BUFFERS, "proto_mean")
    }
    loaded = p35.load_adapter_bundle(bundle_dir, model2, stack2)
    assert loaded["param_count"] == expected_param_count
    assert loaded["restored_params"] == len(expected_param_names)
    assert set(loaded["restored_buffers"]) == {
        *(f"moe.router.{name}" for name in p35._ADAPTER_BUNDLE_PROTO_BUFFERS),
        "moe.router.proto_mean",
    }
    model2_params = dict(model2.named_parameters())
    for name, param in model.named_parameters():
        if not name.startswith("moe."):
            continue
        target = model2_params[name]
        assert torch.equal(param.detach().cpu(), target.detach().cpu()), name
        assert int(target.data_ptr()) == param_ptrs[name]
    for name in (*p35._ADAPTER_BUNDLE_PROTO_BUFFERS, "proto_mean"):
        source = getattr(stack.router, name).detach().cpu()
        target = getattr(stack2.router, name)
        assert torch.equal(source, target.detach().cpu()), name
        assert int(target.data_ptr()) == buffer_ptrs[name]
    # proto_probation is intentionally omitted from the bundle.
    assert all(int(v) == 9 for v in stack2.router.proto_probation.tolist())

    # Uncentered bundle omits proto_mean and loading it clears a non-zero
    # target proto_mean in place.
    model3, stack3 = _make_tiny_stack(routing="proto", seed=13, split_layer=1)
    with torch.no_grad():
        stack3.router.proto_mean.zero_()
    uncentered_dir = tmp_path / "bundle_uncentered"
    saved_uncentered = p35.save_adapter_bundle(
        uncentered_dir,
        model3,
        stack3,
        metadata={**metadata, "centered_l6_proto": False},
    )
    assert saved_uncentered["param_count"] == expected_param_count
    arrays_uncentered = _read_npz(uncentered_dir / "adapter.npz")
    assert "moe.router.proto_mean" not in arrays_uncentered
    assert "moe.router.proto_probation" not in arrays_uncentered
    model4, stack4 = _make_tiny_stack(routing="proto", seed=14, split_layer=1)
    with torch.no_grad():
        stack4.router.proto_mean.fill_(0.75)
    mean_ptr = int(stack4.router.proto_mean.data_ptr())
    mean_param_ptrs = {
        name: int(param.data_ptr())
        for name, param in model4.named_parameters()
        if name.startswith("moe.")
    }
    loaded_uncentered = p35.load_adapter_bundle(uncentered_dir, model4, stack4)
    assert "moe.router.proto_mean" not in loaded_uncentered["restored_buffers"]
    assert torch.equal(
        stack4.router.proto_mean.detach().cpu(), torch.zeros(32, dtype=torch.float32)
    )
    assert int(stack4.router.proto_mean.data_ptr()) == mean_ptr
    model4_params = dict(model4.named_parameters())
    for name, param in model3.named_parameters():
        if not name.startswith("moe."):
            continue
        assert torch.equal(
            param.detach().cpu(), model4_params[name].detach().cpu()
        ), name
        assert int(model4_params[name].data_ptr()) == mean_param_ptrs[name]

    # Tamper matrix: all reject before mutating the target stack.
    def _fresh_target():
        target_model, target_stack = _make_tiny_stack(
            routing="proto", seed=15, split_layer=1
        )
        with torch.no_grad():
            for name, param in target_model.named_parameters():
                if name.startswith("moe."):
                    param.add_(0.5)
            target_stack.router.proto_mean.fill_(0.25)
        return target_model, target_stack

    def _assert_unchanged(target_model, target_stack, before_model, before_stack):
        for name, param in target_model.named_parameters():
            if name.startswith("moe."):
                assert torch.equal(
                    param.detach().cpu(), before_model[name]
                ), name
        for name, value in before_stack.items():
            assert np.array_equal(
                getattr(target_stack.router, name).detach().cpu().numpy(), value
            ), name

    # Size/hash tamper.
    bad_size = tmp_path / "bad_size"
    shutil.copytree(bundle_dir, bad_size)
    with (bad_size / "adapter.npz").open("ab") as handle:
        handle.write(b"\0")
    target_model, target_stack = _fresh_target()
    before_model = {
        name: param.detach().cpu().clone()
        for name, param in target_model.named_parameters()
        if name.startswith("moe.")
    }
    before_stack = _router_tensor_snapshot(target_stack)
    with pytest.raises(ValueError, match="mismatch"):
        p35.load_adapter_bundle(bad_size, target_model, target_stack)
    _assert_unchanged(target_model, target_stack, before_model, before_stack)

    bad_config = tmp_path / "bad_config"
    shutil.copytree(bundle_dir, bad_config)
    config_path = bad_config / "config.json"
    config_path.write_text(config_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        p35.load_adapter_bundle(bad_config, target_model, target_stack)
    _assert_unchanged(target_model, target_stack, before_model, before_stack)

    # Missing required array.
    bad_missing = tmp_path / "bad_missing"
    shutil.copytree(bundle_dir, bad_missing)
    missing_arrays = _read_npz(bad_missing / "adapter.npz")
    missing_arrays.pop("moe.router.proto_centroids")
    _write_npz(bad_missing / "adapter.npz", missing_arrays)
    _refresh_manifest(bad_missing)
    with pytest.raises(ValueError, match="missing arrays"):
        p35.load_adapter_bundle(bad_missing, target_model, target_stack)
    _assert_unchanged(target_model, target_stack, before_model, before_stack)

    # Unexpected extra array.
    bad_extra = tmp_path / "bad_extra"
    shutil.copytree(bundle_dir, bad_extra)
    extra_arrays = _read_npz(bad_extra / "adapter.npz")
    extra_arrays["moe.router.extra"] = np.zeros(1, dtype=np.float32)
    _write_npz(bad_extra / "adapter.npz", extra_arrays)
    _refresh_manifest(bad_extra)
    with pytest.raises(ValueError, match="unexpected arrays"):
        p35.load_adapter_bundle(bad_extra, target_model, target_stack)
    _assert_unchanged(target_model, target_stack, before_model, before_stack)

    # Parameter shape mismatch must be rejected atomically (no earlier tensor
    # gets partially restored).
    bad_shape = tmp_path / "bad_shape"
    shutil.copytree(bundle_dir, bad_shape)
    shape_arrays = _read_npz(bad_shape / "adapter.npz")
    first_param = sorted(expected_param_names)[0]
    arr = shape_arrays[first_param]
    shape_arrays[first_param] = np.zeros(
        tuple(arr.shape[:-1]) + (int(arr.shape[-1]) + 1,), dtype=arr.dtype
    )
    _write_npz(bad_shape / "adapter.npz", shape_arrays)
    _refresh_manifest(bad_shape)
    with pytest.raises(ValueError, match="shape mismatch"):
        p35.load_adapter_bundle(bad_shape, target_model, target_stack)
    _assert_unchanged(target_model, target_stack, before_model, before_stack)

    # Optional proto_mean shape mismatch is also validated before any copy.
    bad_mean_shape = tmp_path / "bad_mean_shape"
    shutil.copytree(bundle_dir, bad_mean_shape)
    mean_arrays = _read_npz(bad_mean_shape / "adapter.npz")
    mean_arrays["moe.router.proto_mean"] = np.zeros(7, dtype=np.float32)
    _write_npz(bad_mean_shape / "adapter.npz", mean_arrays)
    _refresh_manifest(bad_mean_shape)
    with pytest.raises(ValueError, match="shape mismatch"):
        p35.load_adapter_bundle(bad_mean_shape, target_model, target_stack)
    _assert_unchanged(target_model, target_stack, before_model, before_stack)


@requires_torch
def test_tiny_joint_and_order_free_end_to_end_artifact_and_bundle(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    parser = p35.build_parser()
    common = [
        "--mode", "cl_eval", "--cl-arm", "JOINT",
        "--data-dir", str(up_dir),
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
        "--seed", "5",
        "--batch-size", "2", "--grad-accum", "1",
        "--steps-per-task", "1", "--max-steps", "3",
        "--max-eval-bytes", "80100",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ]
    out_dir = tmp_path / "out_joint_order_free"
    bundle_dir = tmp_path / "joint_bundle"
    res = p35.run_cl_eval(
        parser.parse_args(
            common
            + [
                "--order-free-joint",
                "--save-adapter",
                "--save-adapter-dir", str(bundle_dir),
                "--out-dir", str(out_dir),
            ]
        )
    )
    assert res["status"] == "COMPLETED"
    assert res["cl_arm"] == "JOINT"
    assert res["training"]["global_step"] == 3
    assert res["training"]["tokens_trained"] == 3 * 2 * 1 * 32
    assert res["param_accounting"]["router_params"] == 0
    assert res["param_accounting"]["router_all_params"] == 33
    assert res["param_accounting"]["allocated_experts"] == 1
    assert res["param_accounting"]["trainable_adapter_params"] == 2176
    assert res["joint_param_accounting"]["per_expert"] == 2176
    assert res["joint_param_accounting"]["router_params"] == 0
    assert res["trainable_adapter_params"] == 2176

    optimizer = res["optimizer"]
    assert [group["role"] for group in optimizer["groups"]] == ["expert"]
    assert optimizer["n_elements"] == 2176
    assert optimizer["n_tensors"] == optimizer["groups"][0]["n_tensors"] > 0
    assert optimizer["groups"][0]["lr"] == pytest.approx(3e-4)
    assert optimizer["groups"][0]["weight_decay"] == pytest.approx(0.01)

    meta = res["order_free_joint"]
    assert meta["enabled"] is True and meta["order_free"] is True
    assert meta["perm_seed"] == 5 + 100003
    assert meta["rank"] == 4 and meta["alpha"] == pytest.approx(8.0)
    assert meta["n_experts"] == 1 and meta["max_experts"] == 1
    assert meta["routing"] == "oracle" and meta["use_shared_expert"] is False
    assert meta["router_params"] == 0 and meta["router_all_params"] == 33
    assert meta["adapter_params"] == 2176
    assert meta["scale"] == pytest.approx(2.0)
    stream_identity = meta["stream_identity"]
    assert res["stream_identity"] == stream_identity
    assert stream_identity["kind"] == "order_free_joint"
    assert stream_identity["total_slots"] == 3 * 1 * 2 * 1
    assert stream_identity["total_steps"] == 3
    assert stream_identity["total_tokens"] == 6 * 32
    assert stream_identity["perm_seed"] == 5 + 100003

    corpus = cl_data.load_corpus(cl_dir, verify_disjoint=True)
    expected_stream = cl_data.OrderFreeJointStream(
        corpus,
        steps_per_task=1,
        batch_size=2,
        grad_accum=1,
        seq_len=32,
        seed=5,
        replay_ratio=0.25,
        prior_replay_ratio=0.0,
        synth_ratio=cl_data.SYNTH_TRAIN_MIX,
    )
    expected_identity = expected_stream.identity()
    for key in (
        "kind", "steps_per_task", "total_steps", "total_slots", "slots_per_step",
        "total_tokens", "seq_len", "batch_size", "grad_accum", "seed",
        "perm_seed", "replay_ratio", "prior_replay_ratio", "synth_ratio",
        "source_counts", "stage_counts", "stage_source_counts",
    ):
        assert stream_identity[key] == expected_identity[key], key
    for key in (
        "steps_per_task", "total_steps", "total_slots", "slots_per_step",
        "total_tokens", "seq_len", "batch_size", "grad_accum", "seed",
        "perm_seed", "replay_ratio", "prior_replay_ratio", "synth_ratio",
        "source_counts", "stage_counts", "stage_source_counts",
    ):
        assert meta[key] == expected_identity[key], key
    assert res["training"]["stages"]["T1"]["steps_completed"] == 1
    assert res["training"]["stages"]["T2"]["steps_completed"] == 1
    assert res["training"]["stages"]["T3"]["steps_completed"] == 1
    assert res["training"]["stages"]["T1"]["loss"] is not None
    assert "hf_upload" not in res

    # Adapter bundle is wired into the artifact and written on disk.
    assert res["adapter_bundle"]["dir"] == str(bundle_dir)
    for name in p35.ADAPTER_BUNDLE_FILES:
        assert (bundle_dir / name).is_file()
    bundle_cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    assert bundle_cfg["arm"] == "JOINT" and bundle_cfg["cl_arm"] == "JOINT"
    assert bundle_cfg["order_free_joint"] is True
    assert bundle_cfg["rank"] == 4 and bundle_cfg["alpha"] == pytest.approx(8.0)
    assert bundle_cfg["split_layer"] == 1
    assert bundle_cfg["n_experts"] == 1 and bundle_cfg["max_experts"] == 1
    assert bundle_cfg["routing"] == "oracle"
    assert bundle_cfg["seed"] == 5
    assert bundle_cfg["prereg_hash"] == res["prereg_hash"]
    assert bundle_cfg["core_version_hash"] == res["core_version_hash"]
    bundle_manifest = json.loads(
        (bundle_dir / "manifest.json").read_text(encoding="utf-8")
    )
    # JOINT saves every moe.* parameter (2176 trainable adapter params plus
    # the frozen oracle projection's 33 params).
    assert bundle_manifest["param_count"] == 2176 + 33
    assert res["adapter_bundle"]["param_count"] == 2176 + 33
    joint_arrays = _read_npz(bundle_dir / "adapter.npz")
    assert "moe.router.proj.weight" in joint_arrays
    assert "moe.router.proj.bias" in joint_arrays
    assert "moe.router.proto_centroids" not in joint_arrays

    artifact_path = out_dir / "cl_joint.json"
    assert artifact_path.is_file()
    written = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert written["status"] == "COMPLETED"
    assert written["order_free_joint"]["enabled"] is True
    assert written["stream_identity"]["kind"] == "order_free_joint"
    assert written["adapter_bundle"]["param_count"] == 2176 + 33

    # Sequential JOINT has the same single-adapter accounting, without the
    # order-free permutation metadata or bundle save.
    seq_out = tmp_path / "out_joint_seq"
    seq = p35.run_cl_eval(parser.parse_args(common + ["--out-dir", str(seq_out)]))
    assert seq["status"] == "COMPLETED"
    assert seq["param_accounting"]["router_params"] == 0
    assert seq["param_accounting"]["router_all_params"] == 33
    assert seq["joint_param_accounting"]["per_expert"] == 2176
    assert seq["optimizer"]["n_elements"] == 2176
    seq_meta = seq["order_free_joint"]
    assert seq_meta["enabled"] is False and seq_meta["order_free"] is False
    seq_identity = seq_meta["stream_identity"]
    assert seq["stream_identity"] == seq_identity
    assert seq_identity["kind"] == "sequential_joint"
    assert seq_identity["perm_seed"] is None
    assert seq_identity["total_slots"] == 6 and seq_identity["total_steps"] == 3
    assert seq_identity["stage_counts"] == {"T1": 2, "T2": 2, "T3": 2}
    assert seq_identity["total_tokens"] == 6 * 32
    assert sum(seq_identity["source_counts"].values()) == 6
    assert "adapter_bundle" not in seq


@requires_torch
def test_tiny_proto_cl_eval_logs_both_file_majority_and_unpinned_per_query(tmp_path: Path):
    up_dir = _make_fake_upcycle_dir(tmp_path)
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    # Ensure each task's held-out eval split (last 2 of 20 docs) exceeds
    # ce_ruler.min_disjoint_bytes(3, 20_000) == 80_003 bytes so #22's short-blob
    # guard measures T1/T2/T3 without weakening the guard itself.
    for task in ("t1", "t2", "t3"):
        task_path = cl_dir / f"{task}.txt"
        raw_docs = task_path.read_text(encoding="utf-8").split("\n\n")
        assert len(raw_docs) == 20
        pad_unit = f" {task}_eval_pad"
        pad_len = (41_000 // len(pad_unit)) + 1
        raw_docs[-2] = f"{raw_docs[-2]}{pad_unit * pad_len}_a"
        raw_docs[-1] = f"{raw_docs[-1]}{pad_unit * pad_len}_b"
        task_path.write_text("\n\n".join(raw_docs), encoding="utf-8")
    parser = p35.build_parser()
    out_dir = tmp_path / "out_proto_dual"
    res = p35.run_cl_eval(
        parser.parse_args(
            [
                "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
                "--data-dir", str(up_dir),
                "--cl-data-dir", str(cl_dir),
                "--eval-dir", str(ev_dir),
                "--eval-shift-dir", str(ev_s_dir),
                "--out-dir", str(out_dir),
                "--split-layer", "1", "--rank", "4", "--alpha", "8.0",
                "--sim-threshold", "0.50",
                "--batch-size", "2", "--grad-accum", "1",
                "--steps-per-task", "1", "--max-steps", "1",
                "--max-eval-bytes", "80100",
                "--allow-diag-over-cap",
                "--device", "cpu", "--precision", "fp32", "--tiny-model",
            ]
        )
    )
    assert res["status"] == "COMPLETED"
    assert res["cl_arm"] == "B2_PROTO"
    assert res["training"]["global_step"] == 1
    assert res["eval_max_bytes"] == 80100
    times = res["evaluation"]["stages"]
    assert times["T0"] > 0 and times["after_T1"] > 0
    assert times["after_T2"] == times["after_T3"] == 0
    assert res["evaluation"]["elapsed_s"] == sum(times.values())
    for task in ("T1", "T2", "T3"):
        assert res["training"]["stages"][task]["eval_elapsed_s"] == times[f"after_{task}"]
    assert all("ce_v1_legacy" not in point for point in res["eval"].values())
    assert "unpinned_per_query" in res["derived"]

    required_entry_keys = {
        "status", "mode", "bpb", "se_bpb", "nats_per_byte", "se",
        "n_units", "n_bytes", "slot_counts", "slot_confusion",
        "dominant_slot", "purity", "expected_slot", "routing_accuracy",
        "per_query",
    }
    for point_label in ("T0", "after_T1", "after_T2", "after_T3"):
        point = res["eval"][point_label]
        assert "eval_routing" in point
        unpinned = point["unpinned_per_query"]
        assert set(unpinned) == set(EVAL_SETS)
        for set_name in EVAL_SETS:
            entry = unpinned[set_name]
            assert required_entry_keys <= set(entry), (point_label, set_name)
            assert entry["mode"] == "unpinned_per_query"
            assert entry["status"] in ("MEASURED", "SKIPPED", "FAILED")
            assert len(entry["slot_counts"]) == 4
            assert sum(entry["slot_counts"]) == entry["n_units"]
            assert entry["n_units"] == len(entry["per_query"])
            assert entry["slot_counts"] == [
                sum(1 for record in entry["per_query"] if record["slot"] == slot)
                for slot in range(4)
            ]
            if entry["status"] == "MEASURED":
                assert math.isfinite(entry["bpb"])
                assert entry["bpb"] == pytest.approx(
                    cl_eval.bpb_from_nats(entry["nats_per_byte"])
                )
                assert entry["se_bpb"] >= 0.0
                assert entry["dominant_slot"] in range(4)
                assert 0.0 <= entry["purity"] <= 1.0
                if entry["dominant_slot"] is not None:
                    assert entry["purity"] == pytest.approx(
                        entry["slot_counts"][entry["dominant_slot"]]
                        / entry["n_units"]
                    )
            else:
                assert entry["bpb"] is None
        # T0 has no expected task slots yet, so every unpinned entry's
        # expected slot fields are unset.
        if point_label == "T0":
            for entry in unpinned.values():
                assert entry["expected_slot"] is None
                assert entry["routing_accuracy"] is None

    # File-majority primary evaluation keys remain alongside the unpinned log.
    for set_name in ("probes_eval", "probes_eval_shift", "synth_fact_eval", "fw_retain_eval"):
        assert set_name in res["eval"]["T0"]
        assert "routed_expert" in res["eval"]["T0"][set_name]
    for task in ("T1", "T2", "T3"):
        assert f"{task}_eval" in res["eval"]["T0"]

    # Beyond max_steps=1 the zero-stage eval points copy prior points, keeping
    # the unpinned block intact.
    assert "copied_from" not in res["eval"]["after_T1"]
    assert res["eval"]["after_T2"]["copied_from"] == "after_T1"
    assert res["eval"]["after_T3"]["copied_from"] == "after_T2"
    assert res["eval"]["after_T2"]["unpinned_per_query"] == res["eval"]["after_T1"]["unpinned_per_query"]

    derived = res["derived"]["unpinned_per_query"]
    assert {
        "BWT_majority", "BWT_unpinned", "delta_pinning",
        "per_task_BWT_unpinned", "per_task_delta_pinning",
        "routing_summary_after_T3",
    } <= set(derived)
    assert derived["BWT_majority"] == res["derived"]["BWT"]
    assert set(derived["per_task_BWT_unpinned"]) == {"T1", "T2", "T3"}
    assert set(derived["per_task_delta_pinning"]) == {"T1", "T2", "T3"}
    for task in ("T1", "T2", "T3"):
        assert derived["per_task_BWT_unpinned"][task] is not None
        if res["derived"]["RETAIN"].get(task) is None:
            assert derived["per_task_delta_pinning"][task] is None
    assert derived["BWT_unpinned"] is not None
    expected_bwt = float(
        np.mean(list(derived["per_task_BWT_unpinned"].values()))
    )
    assert derived["BWT_unpinned"] == pytest.approx(expected_bwt)
    if derived["BWT_majority"] is None:
        assert derived["delta_pinning"] is None
    else:
        assert derived["delta_pinning"] == pytest.approx(
            expected_bwt - float(derived["BWT_majority"])
        )
    routing_summary = derived["routing_summary_after_T3"]
    assert set(routing_summary) == set(EVAL_SETS)
    for set_name in EVAL_SETS:
        assert set(routing_summary[set_name]) == {
            "routing_accuracy", "dominant_slot", "purity", "slot_confusion"
        }
        entry = res["eval"]["after_T3"]["unpinned_per_query"][set_name]
        assert routing_summary[set_name]["dominant_slot"] == entry["dominant_slot"]
        assert routing_summary[set_name]["purity"] == entry["purity"]

    artifact_path = out_dir / "cl_b2_proto.json"
    assert artifact_path.is_file()
    written = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert "unpinned_per_query" in written["derived"]
    assert "unpinned_per_query" in written["eval"]["T0"]
