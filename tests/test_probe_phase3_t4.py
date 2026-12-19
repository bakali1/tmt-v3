"""Lightweight import/arg gates for the T4 probe + resume-hub smoke tools.

CPU only and fast: the probe's ``--dry-run`` validates the case mapping without
CUDA, ``--help`` works with or without torch, and the smoke tool's pure helpers
(tag namespace, latest-ref suppression) are checked without a GPU or network.
The real probe/smoke paths run on a T4 - never here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import probe_phase3_t4 as probe  # noqa: E402
import smoke_phase3_resume_hub as smoke  # noqa: E402


# ---------------------------------------------------------------------------
# CLI surfaces
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("module", [probe, smoke])
def test_help_exits_zero(module, capsys):
    with pytest.raises(SystemExit) as excinfo:
        module.main(["--help"])
    assert excinfo.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


# ---------------------------------------------------------------------------
# probe: case mapping without CUDA
# ---------------------------------------------------------------------------
def test_probe_dry_run_maps_every_case_without_cuda(capsys):
    for case in probe.CASE_CHOICES:
        assert probe.main(["--case", case, "--dry-run"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["case"] == case
        assert payload["status"] == "dry-run"
        assert payload["requires_cuda"] is True
        batch, n_heads, head_dim, compile_model, diagnostic = probe.CASES[case]
        assert payload["batch"] == batch
        assert payload["n_heads"] == n_heads
        assert payload["head_dim"] == head_dim
        assert payload["compile"] is compile_model
        assert payload["diagnostic"] is diagnostic


def test_probe_cases_are_the_locked_mapping():
    assert probe.case_spec("b8") == {
        "case": "b8", "batch": 8, "n_heads": 8, "head_dim": 80,
        "compile": False, "diagnostic": False,
    }
    assert probe.case_spec("b8c")["compile"] is True
    assert probe.case_spec("b16")["batch"] == 16
    assert probe.case_spec("b32")["batch"] == 32
    h10 = probe.case_spec("h10")
    assert (h10["n_heads"], h10["head_dim"]) == (10, 64)
    assert h10["diagnostic"] is True
    with pytest.raises(probe.ProbeError, match="unknown case"):
        probe.case_spec("b64")


def test_probe_config_is_the_locked_substrate_without_torch():
    cfg = probe.pretrain_config("b8c", seq_len=1024, seed=0, steps=20)
    assert (cfg.d_model, cfg.n_layers, cfg.d_ff, cfg.window, cfg.chunk) == (
        640, 12, 1280, 512, 64,
    )
    assert cfg.batch_size == 8
    assert cfg.precision == "fp16-amp"
    assert cfg.extras["n_heads"] == 8
    assert cfg.extras["torch_compile"] is True
    assert cfg.extras["grad_clip"] == 1.0
    assert probe.pretrain_config("h10", seq_len=1024, seed=0, steps=1).extras[
        "n_heads"
    ] == 10


# ---------------------------------------------------------------------------
# smoke: throwaway namespace + latest-ref suppression (no GPU, no network)
# ---------------------------------------------------------------------------
def test_smoke_tags_are_throwaway_and_never_phase3_window():
    assert smoke.SMOKE_PREFIX == "phase3-smoke-"
    assert not smoke.SMOKE_PREFIX.startswith("phase3-window")
    assert smoke.EXPECTED_REPO == "bakali1/tmt3-check-points"


def test_smoke_config_switches_compile_with_the_mode(tmp_path):
    eager = smoke.smoke_config(mode="b8", out_dir=tmp_path, steps=6)
    compiled = smoke.smoke_config(mode="b8c", out_dir=tmp_path, steps=6)
    assert eager.extras["torch_compile"] is False
    assert compiled.extras["torch_compile"] is True
    assert eager.precision == compiled.precision == "fp16-amp"


class _RecordingRemote:
    def __init__(self):
        self.moved = []

    def set_latest(self, manifest):
        self.moved.append(manifest)

    def list_tags(self):
        return ["phase3-smoke-b8-a-window-final-step000006"]


def test_smoke_remote_wrapper_never_moves_the_latest_ref():
    inner = _RecordingRemote()
    guarded = smoke._NoLatestRemote(inner)
    guarded.set_latest("manifest")
    assert guarded.suppressed == 1
    assert inner.moved == []  # refs/latest.json is never touched by a smoke run
    assert guarded.list_tags() == ["phase3-smoke-b8-a-window-final-step000006"]
