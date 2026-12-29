"""Pure-Python unit tests for S2-05 Phase 4b integrity fixes (#59, #54, #55, slop)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import run_phase4b_moe as p4b  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.moe import upload as moe_upload  # noqa: E402


# ---------------------------------------------------------------------------
# #59: eval-only adapter package validation
# ---------------------------------------------------------------------------
def test_validate_eval_package_matches():
    cfg = p4b.Phase4bConfig(arm="B0", seed=13)
    expected_tag = moe_upload.expected_phase4b_tag("B0", 13)
    pkg = SimpleNamespace(
        tag=expected_tag,
        core_version_hash="abc123",
        source_path="fake.npz",
    )
    p4b.validate_eval_package(pkg, cfg, expected_core_version_hash="abc123")


def test_validate_eval_package_mismatch_arm_raises():
    cfg = p4b.Phase4bConfig(arm="B0", seed=13)
    wrong_tag = moe_upload.expected_phase4b_tag("B2", 13)
    pkg = SimpleNamespace(tag=wrong_tag, core_version_hash=None, source_path="b2.npz")
    with pytest.raises(ValueError, match="tag"):
        p4b.validate_eval_package(pkg, cfg, path="b2.npz")


def test_validate_eval_package_mismatch_seed_raises():
    cfg = p4b.Phase4bConfig(arm="B0", seed=13)
    wrong_tag = moe_upload.expected_phase4b_tag("B0", 99)
    pkg = SimpleNamespace(tag=wrong_tag, core_version_hash=None, source_path="s99.npz")
    with pytest.raises(ValueError, match="tag"):
        p4b.validate_eval_package(pkg, cfg, path="s99.npz")


def test_validate_eval_package_mismatch_core_hash_raises():
    cfg = p4b.Phase4bConfig(arm="B0", seed=13)
    expected_tag = moe_upload.expected_phase4b_tag("B0", 13)
    pkg = SimpleNamespace(
        tag=expected_tag,
        core_version_hash="deadbeef",
        source_path="fake.npz",
    )
    with pytest.raises(ValueError, match="core_version_hash"):
        p4b.validate_eval_package(pkg, cfg, expected_core_version_hash="cafebabe")


# ---------------------------------------------------------------------------
# #54: custom --base-checkpoint resolution fails loud when unpinned non-file
# ---------------------------------------------------------------------------
def test_resolve_base_path_unpinned_non_file_raises(tmp_path: Path):
    cfg = p4b.Phase4bConfig(
        arm="B0",
        seed=13,
        base_checkpoint="not-a-real-alias-or-file",
        run_dir=str(tmp_path),
    )
    with pytest.raises(p4b.Phase4bError, match="unpinned custom --base-checkpoint"):
        p4b._resolve_base_path(cfg)


def test_resolve_base_path_local_file_allowed(tmp_path: Path):
    ckpt = tmp_path / "custom_base.safetensors"
    ckpt.write_bytes(b"fake-checkpoint-bytes")
    cfg = p4b.Phase4bConfig(
        arm="B0",
        seed=13,
        base_checkpoint=str(ckpt),
        run_dir=str(tmp_path),
    )
    assert p4b._resolve_base_path(cfg) == str(ckpt)


# ---------------------------------------------------------------------------
# #55: actual_source_counts excludes overflow-skipped steps
# ---------------------------------------------------------------------------
def test_actual_source_counts_excludes_skipped_steps():
    # batch_size=2, grad_accum=2 -> 4 slots/step, 3 steps:
    # step 0 -> [0, 1, 0, 1], step 1 -> [2, 2, 2, 2] (skipped), step 2 -> [0, 0, 1, 0]
    stream = SimpleNamespace(
        batch_size=2,
        grad_accum=2,
        choices=[0, 1, 0, 1, 2, 2, 2, 2, 0, 0, 1, 0],
    )
    counts = p4b.actual_source_counts(stream, [0, 2])
    expected = {name: 0 for name in cl_data.SOURCE_ORDER}
    expected[cl_data.SOURCE_ORDER[0]] = 5
    expected[cl_data.SOURCE_ORDER[1]] = 3
    assert counts == expected


# ---------------------------------------------------------------------------
# Slop removal: --force-hashing removed from parser and Phase4bConfig
# ---------------------------------------------------------------------------
def test_force_hashing_removed():
    cfg = p4b.Phase4bConfig(arm="B0", seed=13)
    assert not hasattr(cfg, "force_hashing")
    parser = p4b.build_parser()
    option_strings = {
        opt
        for action in parser._actions
        for opt in action.option_strings
    }
    assert "--force-hashing" not in option_strings
