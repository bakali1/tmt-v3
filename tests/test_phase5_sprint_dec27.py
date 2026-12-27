"""Unit tests for Phase 5 Sprint Dec 27 extensions in run_phase35_upcycle.py.

Covers:
  * HF upload prefix allowlist supporting phase5_sprint_dec27/ while preserving
    all existing safety guards (forbidden repo, traversal, trailing slash);
  * --lora-rank {16, 32, 64} alias to --rank;
  * --max-stage and --stage1-steps CLI validation and prereg hash invariants;
  * tiny end-to-end Stage-1-only (T1) cl_eval execution with B2_PROTO and
    centered L6 cl_train mean + freeze_locked_slots.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
for _entry in (REPO_ROOT / "src", TOOLS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import run_phase35_upcycle as p35  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE",
)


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
        json.dumps(
            {
                "card_id": f"c_{i}",
                "domain": ("T1", "T2", "T3")[i % 3],
                "kind": "exact_span" if i % 2 == 0 else "generation",
                "train_text": f"Fact card {i}: entity_{i} maps to value_{i}.",
            }
        )
        for i in range(12)
    )
    eval_cards = "\n".join(
        json.dumps(
            {
                "card_id": f"c_{i}",
                "domain": ("T1", "T2", "T3")[i % 3],
                "kind": "exact_span" if i % 2 == 0 else "generation",
                "prompt": f"Fact card {i}: entity_{i} maps to ",
                "target": f"value_{i}.",
            }
        )
        for i in range(12)
    )
    (cl_dir / "synth_train.jsonl").write_text(train_cards + "\n", encoding="utf-8")
    (cl_dir / "synth_eval.jsonl").write_text(eval_cards + "\n", encoding="utf-8")
    (ev_dir / "probes.txt").write_text(docs("pe", 6), encoding="utf-8")
    (ev_s_dir / "probes.txt").write_text(docs("pes", 6), encoding="utf-8")
    return cl_dir, ev_dir, ev_s_dir


def test_hf_upload_prefix_roots_allow_phase5_and_block_forbidden():
    assert p35._validate_hf_upload_target(
        "bakali1/p4b-verify-scratch", "phase5_sprint_dec27/batch2_t1_ablation/"
    ) == ("bakali1/p4b-verify-scratch", "phase5_sprint_dec27/batch2_t1_ablation")
    assert p35._validate_hf_upload_target(
        "bakali1/p4b-verify-scratch", "adr0006_gap_to_joint/run1/"
    ) == ("bakali1/p4b-verify-scratch", "adr0006_gap_to_joint/run1")

    for repo, prefix, match in (
        ("bakali1/tmt3-check-points", "phase5_sprint_dec27/x", "forbidden repo"),
        ("Bakali1/TMT3-Check-Points", "phase5_sprint_dec27/x", "forbidden repo"),
        ("bakali1/p4b-verify-scratch", "phase5_sprint_dec27", "must start with"),
        ("bakali1/p4b-verify-scratch", "phase5_sprint_dec27/../bad", r"\.\."),
        ("bakali1/p4b-verify-scratch", "other_prefix/x", "must start with"),
    ):
        with pytest.raises(ValueError, match=match):
            p35._validate_hf_upload_target(repo, prefix)


def test_lora_rank_alias_and_validation():
    parser = p35.build_parser()
    for r in (16, 32, 64):
        args = parser.parse_args(
            ["--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--lora-rank", str(r)]
        )
        assert args.rank == r

    args_custom = parser.parse_args(
        ["--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--rank", "4"]
    )
    assert args_custom.rank == 4

    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--mode", "cl_eval", "--cl-arm", "B2_PROTO", "--lora-rank", "24"]
        )


def test_max_stage_and_stage1_steps_validation_and_prereg_invariance(tmp_path: Path):
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    base_argv = [
        "--mode", "cl_eval",
        "--cl-arm", "B2_PROTO",
        "--tiny-model",
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--dry-run",
    ]
    parser = p35.build_parser()

    r_default = p35.run_cl_eval(parser.parse_args(base_argv))
    assert "max_stage" not in r_default["prereg"]
    assert "stage1_steps" not in r_default["prereg"]

    r_s1 = p35.run_cl_eval(
        parser.parse_args(base_argv + ["--max-stage", "1", "--stage1-steps", "1200"])
    )
    assert r_s1["prereg"]["max_stage"] == 1
    assert r_s1["prereg"]["stage1_steps"] == 1200
    assert r_s1["prereg_hash"] != r_default["prereg_hash"]

    # Invalid ranges
    for bad in (["--max-stage", "0"], ["--max-stage", "4"], ["--stage1-steps", "0"]):
        with pytest.raises(ValueError):
            p35.run_cl_eval(parser.parse_args(base_argv + bad))

    # Incompatible with --order-free-joint
    joint_argv = [
        "--mode", "cl_eval",
        "--cl-arm", "JOINT",
        "--order-free-joint",
        "--tiny-model",
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--dry-run",
    ]
    for bad in (["--max-stage", "1"], ["--stage1-steps", "600"]):
        with pytest.raises(ValueError, match="cannot be combined with --order-free-joint"):
            p35.run_cl_eval(parser.parse_args(joint_argv + bad))


@requires_torch
def test_tiny_stage1_only_cl_eval_end_to_end(tmp_path: Path):
    cl_dir, ev_dir, ev_s_dir = _make_fake_cl_dirs(tmp_path)
    out_path = tmp_path / "t1_only.json"
    argv = [
        "--mode", "cl_eval",
        "--cl-arm", "B2_PROTO",
        "--centered-l6-proto",
        "--proto-mean-source", "cl_train",
        "--freeze-locked-slots",
        "--sim-threshold", "0.20",
        "--tiny-model",
        "--split-layer", "2",
        "--rank", "4",
        "--alpha", "8.0",
        "--centroid-windows-per-file", "2",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps-per-task", "1",
        "--stage1-steps", "2",
        "--max-stage", "1",
        "--max-eval-bytes", "1024",
        "--device", "cpu",
        "--precision", "fp32",
        "--cl-data-dir", str(cl_dir),
        "--eval-dir", str(ev_dir),
        "--eval-shift-dir", str(ev_s_dir),
        "--out", str(out_path),
    ]
    art = p35.run_cl_eval(p35.build_parser().parse_args(argv))
    assert art["status"] == "COMPLETED"
    assert art["max_stage"] == 1
    assert art["stage1_steps"] == 2
    assert art["stages_executed"] == ["T1"]
    assert list(art["eval"].keys()) == ["T0", "after_T1"]
    assert list(art["training"]["stages"].keys()) == ["T1"]
    assert art["training"]["stages"]["T1"]["steps"] == 2
    assert art["training"]["global_step"] == 2
    acq_t1 = art["derived"]["ACQUIRE"]["T1"]
    assert acq_t1 is not None and math.isfinite(float(acq_t1))
    assert art["derived"]["RETAIN"]["T1"] is None
    assert art["derived"]["BWT"] is None
    assert "unpinned_per_query" in art["eval"]["after_T1"]
    assert out_path.is_file()
