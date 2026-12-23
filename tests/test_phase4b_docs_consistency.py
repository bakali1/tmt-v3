"""Consistency gates for the Phase 4b docs/status headers (Issue #4).

Fast CPU-only: reads the three tracked docs and asserts they keep the
reconciled facts and do not regress to stale status claims.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DRAFT = REPO_ROOT / "docs" / "notes" / "phase4b-adapter-moe-draft.md"
LAUNCH = REPO_ROOT / "docs" / "notes" / "phase4b-t4-launch.md"
README = REPO_ROOT / "README.md"

DOCS = [DRAFT, LAUNCH, README]

# Status claims that were true at some point but are stale now: Phase 4b has
# code, has run on a T4, and the repo is well past Phase 0.
STALE_CLAIMS = [
    "no 4b code",
    "nothing has been run on a t4 for phase 4b",
    "current scope: phase 0",
    "is_smoke",
    "no fp16-amp path",
    "not yet written",
    "~900 sleep steps",
]


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _lower(path: Path) -> str:
    return _text(path).lower()


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_docs_do_not_regress_to_stale_status_claims(path: Path) -> None:
    assert path.is_file(), f"missing {path}"
    low = _lower(path)
    for stale in STALE_CLAIMS:
        assert stale not in low, f"{path.name} regressed to stale claim: {stale!r}"


def test_draft_documents_dropless_capacity_default() -> None:
    text = _text(DRAFT)
    assert "capacity_factor=None" in text
    assert "dropless" in text.lower()
    # Legacy arms must stay reproducible with the old factor.
    assert "1.25" in text
    for arm in ("B0_R64", "B2_PROTO", "B3_FIXED", "B2_PROTO_V2", "B3_V2", "B0_ASYM"):
        assert arm in text, f"draft does not name post-audit arm {arm}"


def test_draft_documents_zero_gradient_step_sleep() -> None:
    text = _text(DRAFT)
    assert "0 gradient steps" in text
    assert "sleep.py" in text
    assert "defers" in text


def test_draft_documents_wake_time_spawn() -> None:
    text = _text(DRAFT)
    assert "wake training" in text.lower()
    assert "spawner.observe" in text
    assert "activate_expert" in text


def test_launch_note_documents_current_state_and_constraints() -> None:
    text = _text(LAUNCH)
    assert "0 gradient steps" in text
    assert "RESULTS.md" in text
    for arm in ("B2_PROTO_V2", "B3_V2", "B0_ASYM"):
        assert arm in text, f"launch note does not name current arm {arm}"
    # Short runs must cap steps, never switch into smoke mode.
    assert "--max-steps 1" in text
    assert "Never use `--smoke-steps`" in text
    # MX150 fit and precision constraints.
    assert "b2 x accum 4" in text
    assert "FP32" in text


def test_readme_points_at_current_scope_sources() -> None:
    text = _text(README)
    assert "Phase 0-3" in text
    assert "Phase 4a" in text and "Phase 4b" in text
    assert "RESULTS.md" in text
    assert "docs/adr/" in text


def test_arms_hyperparams_match_the_documented_defaults() -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from tmt3.moe import arms as moe_arms  # noqa: PLC0415

    dropless = ("B0_R64", "B2_PROTO", "B3_FIXED", "B2_PROTO_V2", "B3_V2", "B0_ASYM")
    for arm in dropless:
        assert moe_arms.ARM_HYPERPARAMS[arm]["capacity_factor"] is None, arm
    for arm in ("B2", "B3"):
        assert moe_arms.ARM_HYPERPARAMS[arm]["capacity_factor"] == 1.25, arm
    assert moe_arms.ARM_HYPERPARAMS["B3"]["max_experts"] == 4
    assert moe_arms.ARM_HYPERPARAMS["B3"]["spawn"]["delta_bpb"] == 0.25
    assert moe_arms.ARM_HYPERPARAMS["B3"]["sleep"]["min_trust_tier"] == "T2"


def test_runner_uses_is_tiny_for_smoke_steps() -> None:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import run_phase4b_moe as phase4b  # noqa: PLC0415

    smoke = phase4b.Phase4bConfig(batch_size=2, grad_accum=4, smoke_steps=1)
    capped = phase4b.Phase4bConfig(batch_size=2, grad_accum=4, max_steps=1)
    assert smoke.is_tiny is True
    assert capped.is_tiny is False
