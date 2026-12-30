"""Pure-Python unit tests for S2-05 Phase 4b integrity fixes (#59, #54, #55, slop)."""

from __future__ import annotations

import hashlib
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


@pytest.mark.parametrize("bad_tag", [None, "", "   "])
def test_validate_eval_package_rejects_missing_or_empty_tag(bad_tag):
    cfg = p4b.Phase4bConfig(arm="B0", seed=13)
    pkg = SimpleNamespace(tag=bad_tag, core_version_hash="abc123", source_path="x.npz")
    with pytest.raises(ValueError, match="has no tag"):
        p4b.validate_eval_package(pkg, cfg, path="x.npz")


@pytest.mark.parametrize("bad_core", [None, "", "   "])
def test_validate_eval_package_rejects_missing_core_hash_when_expected(bad_core):
    cfg = p4b.Phase4bConfig(arm="B0", seed=13)
    expected_tag = moe_upload.expected_phase4b_tag("B0", 13)
    pkg = SimpleNamespace(tag=expected_tag, core_version_hash=bad_core, source_path="x.npz")
    with pytest.raises(ValueError, match="missing core_version_hash"):
        p4b.validate_eval_package(pkg, cfg, expected_core_version_hash="cafebabe")


def test_eval_only_caller_passes_expected_core_version_hash():
    text = (REPO_ROOT / "tools" / "run_phase4b_moe.py").read_text(encoding="utf-8")
    assert "expected_core_version_hash=expected_core_version_hash" in text
    assert "moe_experts.compute_core_version_hash(model)" in text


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
    cfg_sha = p4b.Phase4bConfig(
        arm="B0",
        seed=13,
        base_checkpoint=str(ckpt),
        base_checkpoint_sha256="a" * 64,
        run_dir=str(tmp_path),
    )
    assert p4b._resolve_base_path(cfg_sha) == str(ckpt)
    cfg_opt = p4b.Phase4bConfig(
        arm="B0",
        seed=13,
        base_checkpoint=str(ckpt),
        allow_unverified_base=True,
        run_dir=str(tmp_path),
    )
    assert p4b._resolve_base_path(cfg_opt) == str(ckpt)
    cfg_bare = p4b.Phase4bConfig(
        arm="B0",
        seed=13,
        base_checkpoint=str(ckpt),
        run_dir=str(tmp_path),
    )
    with pytest.raises(p4b.Phase4bError, match="requires --base-checkpoint-sha256"):
        p4b._resolve_base_path(cfg_bare)


def test_custom_base_checkpoint_sha_flags_exposed():
    parser = p4b.build_parser()
    opts = {opt for action in parser._actions for opt in action.option_strings}
    assert "--base-checkpoint-sha256" in opts
    assert "--allow-unverified-base" in opts
    args = parser.parse_args(
        [
            "--base-checkpoint", "custom.npz",
            "--base-checkpoint-sha256", "a" * 64,
            "--allow-unverified-base",
        ]
    )
    cfg = p4b.config_from_args(args, parser)
    assert cfg.base_checkpoint_sha256 == "a" * 64
    assert cfg.allow_unverified_base is True


def test_custom_base_checkpoint_rejects_malformed_sha(tmp_path: Path):
    ckpt = tmp_path / "custom_base.safetensors"
    ckpt.write_bytes(b"fake-checkpoint-bytes")
    cfg = p4b.Phase4bConfig(
        arm="B0",
        seed=13,
        base_checkpoint=str(ckpt),
        base_checkpoint_sha256="not-a-64-hex-sha",
        run_dir=str(tmp_path),
    )
    with pytest.raises(p4b.Phase4bError, match="64-hex"):
        p4b._resolve_base_path(cfg)


def test_custom_base_checkpoint_no_self_attestation_in_source():
    text = (REPO_ROOT / "tools" / "run_phase4b_moe.py").read_text(encoding="utf-8")
    assert "expected_sha = hub.sha256_file" not in text
    assert "--base-checkpoint-sha256" in text
    assert "--allow-unverified-base" in text


def test_build_model_custom_file_requires_sha_or_opt_in(tmp_path: Path, monkeypatch):
    ckpt = tmp_path / "custom_base.safetensors"
    ckpt.write_bytes(b"fake-checkpoint-bytes")
    monkeypatch.setattr(p4b.pretrain, "torch", SimpleNamespace())
    monkeypatch.setattr(p4b.cl_train, "build_model", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(p4b.cl_train, "load_base_weights", lambda *a, **kw: {
        "path": str(ckpt), "sha256": "0" * 64, "param_count": 1, "base_optimizer_entries_ignored": 0,
    })
    for tiny in (False, True):
        cfg = p4b.Phase4bConfig(
            arm="B0",
            seed=13,
            base_checkpoint=str(ckpt),
            tiny_model=tiny,
            run_dir=str(tmp_path),
        )
        with pytest.raises(p4b.Phase4bError, match="requires --base-checkpoint-sha256"):
            p4b.build_model(cfg, device="cpu", base_path=str(ckpt))


def test_local_file_named_like_alias_requires_sha_in_tiny_mode(tmp_path: Path, monkeypatch):
    alias_name = "phase3-window-final-step061035"
    monkeypatch.chdir(tmp_path)
    ckpt = tmp_path / alias_name
    ckpt.write_bytes(b"tampered-local-alias")
    monkeypatch.setattr(p4b.pretrain, "torch", SimpleNamespace())
    monkeypatch.setattr(p4b.cl_train, "build_model", lambda *a, **kw: SimpleNamespace())
    cfg = p4b.Phase4bConfig(
        arm="B0",
        seed=13,
        base_checkpoint=alias_name,
        tiny_model=True,
        run_dir=str(tmp_path),
    )
    with pytest.raises(p4b.Phase4bError, match="requires --base-checkpoint-sha256"):
        p4b._resolve_base_path(cfg)
    with pytest.raises(p4b.Phase4bError, match="requires --base-checkpoint-sha256"):
        p4b.build_model(cfg, device="cpu", base_path=str(ckpt))


def test_build_model_custom_file_accepts_explicit_sha_and_opt_in(tmp_path: Path, monkeypatch):
    ckpt = tmp_path / "custom_base.safetensors"
    ckpt.write_bytes(b"fake-checkpoint-bytes")
    calls = []
    fake_model = SimpleNamespace(
        to=lambda *a, **kw: None,
        train=lambda *a, **kw: None,
        parameters=lambda: [],
        named_parameters=lambda: [],
    )
    fake_router_cfg = SimpleNamespace(warmup_steps=0)
    fake_stack = SimpleNamespace(
        router=SimpleNamespace(config=fake_router_cfg, num_parameters=lambda: 0),
        expert_parameter_count=lambda: 0,
        active_expert_parameter_count=lambda: 0,
        num_parameters=lambda: 0,
    )
    monkeypatch.setattr(p4b.pretrain, "torch", SimpleNamespace())
    monkeypatch.setattr(p4b.cl_train, "build_model", lambda *a, **kw: fake_model)
    monkeypatch.setattr(p4b.moe_arms, "build_arm_stack", lambda *a, **kw: fake_stack)

    def fake_load(model, path, *, expected_sha256=None, verify_sha=True):
        calls.append((expected_sha256, verify_sha))
        return {
            "path": str(path),
            "base_sha256": expected_sha256 or "unverified",
            "step": 0,
            "stream_pos": 0,
            "param_count": 1,
            "base_optimizer_entries_ignored": 0,
        }

    monkeypatch.setattr(p4b.cl_train, "load_base_weights", fake_load)
    sha = "a" * 64
    cfg_sha = p4b.Phase4bConfig(
        arm="B0", seed=13, base_checkpoint=str(ckpt),
        base_checkpoint_sha256=sha.upper(), run_dir=str(tmp_path),
    )
    _, _, info_sha = p4b.build_model(cfg_sha, device="cpu", base_path=str(ckpt))
    assert calls[-1] == (sha, True)
    assert info_sha["base"]["sha_verified"] is True

    cfg_opt = p4b.Phase4bConfig(
        arm="B0", seed=13, base_checkpoint=str(ckpt),
        allow_unverified_base=True, run_dir=str(tmp_path),
    )
    _, _, info_opt = p4b.build_model(cfg_opt, device="cpu", base_path=str(ckpt))
    assert calls[-1] == (None, False)
    assert info_opt["base"]["sha_verified"] is False


def test_build_model_custom_file_mismatched_sha_raises(tmp_path: Path, monkeypatch):
    """A wrong caller sha must fail loud; build_model must never self-attest."""
    ckpt = tmp_path / "custom_base.safetensors"
    ckpt.write_bytes(b"fake-checkpoint-bytes")
    actual_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    captured = {}
    fake_model = SimpleNamespace(
        to=lambda *a, **kw: None,
        train=lambda *a, **kw: None,
        parameters=lambda: [],
        named_parameters=lambda: [],
    )
    fake_stack = SimpleNamespace(
        router=SimpleNamespace(
            config=SimpleNamespace(warmup_steps=0), num_parameters=lambda: 0
        ),
        expert_parameter_count=lambda: 0,
        active_expert_parameter_count=lambda: 0,
        num_parameters=lambda: 0,
    )

    def verifying_load(model, path, *, expected_sha256=None, verify_sha=True):
        captured["expected_sha256"] = expected_sha256
        captured["verify_sha"] = verify_sha
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if verify_sha and expected_sha256 is not None and digest != expected_sha256:
            raise p4b.hub.HubCorruptionError(
                f"base checkpoint sha256 {digest[:12]} != pinned {expected_sha256[:12]}"
            )
        return {
            "path": str(path),
            "base_sha256": digest,
            "step": 0,
            "stream_pos": 0,
            "param_count": 1,
            "base_optimizer_entries_ignored": 0,
        }

    def no_self_attest(path, *a, **kw):
        raise AssertionError("build_model must not hash the file to self-attest")

    monkeypatch.setattr(p4b.pretrain, "torch", SimpleNamespace())
    monkeypatch.setattr(p4b.cl_train, "build_model", lambda *a, **kw: fake_model)
    monkeypatch.setattr(p4b.moe_arms, "build_arm_stack", lambda *a, **kw: fake_stack)
    monkeypatch.setattr(p4b.cl_train, "load_base_weights", verifying_load)
    monkeypatch.setattr(p4b.hub, "sha256_file", no_self_attest)

    bad_cfg = p4b.Phase4bConfig(
        arm="B0", seed=13, base_checkpoint=str(ckpt),
        base_checkpoint_sha256="0" * 64, run_dir=str(tmp_path),
    )
    with pytest.raises(p4b.hub.HubCorruptionError):
        p4b.build_model(bad_cfg, device="cpu", base_path=str(ckpt))
    assert captured["expected_sha256"] == "0" * 64
    assert captured["verify_sha"] is True

    good_cfg = p4b.Phase4bConfig(
        arm="B0", seed=13, base_checkpoint=str(ckpt),
        base_checkpoint_sha256=actual_sha.upper(), run_dir=str(tmp_path),
    )
    _, _, info = p4b.build_model(good_cfg, device="cpu", base_path=str(ckpt))
    assert captured["expected_sha256"] == actual_sha
    assert captured["verify_sha"] is True
    assert info["base"]["sha_verified"] is True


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
