"""Gate for the Phase 2 bake-off runner (W-C5).

CPU-only and fast: no arm is really trained. ``tmt3.train.pretrain.train_arm``
is monkeypatched with fake metric sets, so this gate checks the runner's
decisions, the throughput guard and the artefact contract - not training quality.

Covered:
* decision rule: clear bpb winner, bpb winner rejected by the MX150 floor,
  parity-fail rejection, unmeasured parity is never a pass, tie -> faster arm;
* throughput guard: a fake slow Arm C is capped at the published wall-clock
  cap and runs fewer tokens (marked), a balanced set is not capped;
* the artefact: every arm with every metric field (PENDING marked with the
  exact rima command, never omitted), matched tokens except the capped arm,
  seed-2 winner rerun + confirmation, a failing arm recorded without a crash.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_bakeoff as bakeoff  # noqa: E402
from tmt3.train import pretrain  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures: fake train_arm metric sets
# ---------------------------------------------------------------------------
def _parity(arm: str) -> dict:
    if arm == "hybrid":
        return {"chunkwise_vs_sequential": 3e-5}
    if arm == "tmt0":
        return {"trace_vs_bptt": {"within_layer": 1e-6, "end_to_end": 5e-5}}
    return {}

def _raw(
    arm: str,
    bpb: float,
    *,
    se: float = 0.01,
    train_tok_s: float = 10_000.0,
    inference_tok_s: float = 20.0,
    p99_ms: float = 100.0,
    vram_mb: float = 1500.0,
    parity: dict | None = None,
    include_mx150: bool = True,
    bytes_seen: int | None = None,
) -> dict:
    """One train_arm metrics dict (the contract documented in run_bakeoff)."""
    raw = {
        "bpb": bpb,
        "bpb_se": se,
        "train_tok_s": train_tok_s,
        "parity": _parity(arm) if parity is None else parity,
    }
    if include_mx150:
        raw.update(
            inference_tok_s=inference_tok_s,
            inference_p99_ms=p99_ms,
            vram_mb=vram_mb,
        )
    if bytes_seen is not None:
        raw["bytes_seen"] = bytes_seen
    return raw


def _entry(arm: str, bpb: float, **kwargs) -> dict:
    return bakeoff.normalize_metrics(_raw(arm, bpb, **kwargs), arm)


def _install_fake(monkeypatch, metrics_by_arm: dict, calls: list | None = None) -> None:
    """Monkeypatch the frozen train_arm interface with deterministic metrics."""

    def fake_train_arm(cfg, data, sync_hook=None):
        if calls is not None:
            calls.append(cfg)
        entry = metrics_by_arm[cfg.arm]
        if callable(entry):
            entry = entry(cfg)
        return dict(entry) if entry is not None else {}

    monkeypatch.setattr(pretrain, "train_arm", fake_train_arm)


def _settings(**overrides):
    """Gate-sized settings that never write into the repo (unless asked)."""
    overrides.setdefault("write", False)
    return replace(bakeoff.QUICK, **overrides)


# ---------------------------------------------------------------------------
# decision rule (§8 Phase 2) - pure function
# ---------------------------------------------------------------------------
def test_decision_clear_bpb_winner():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.30),
            "hybrid": _entry("hybrid", 1.10),
            "tmt0": _entry("tmt0", 1.20),
        }
    )
    assert decision["status"] == "DECIDED"
    assert decision["winner"] == "hybrid"
    assert decision["tie_broken_by_speed"] is False
    assert set(decision["rejected"]) == {"window", "tmt0"}
    assert "higher bpb" in decision["rejected"]["window"]["why_not_winner"]


def test_decision_rejects_bpb_winner_below_mx150_floor():
    # hybrid has the best bpb but cannot serve at the MX150 floor.
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.20),
            "hybrid": _entry("hybrid", 1.10, inference_tok_s=10.0),
            "tmt0": _entry("tmt0", 1.30),
        }
    )
    assert decision["winner"] == "window"
    assert decision["rejected"]["hybrid"]["eligible"] is False
    assert "floor" in decision["rejected"]["hybrid"]["why_not_winner"]


def test_decision_rejects_bpb_winner_on_parity_fail():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.20),
            "hybrid": _entry("hybrid", 1.10, parity={"chunkwise_vs_sequential": 1e-2}),
            "tmt0": _entry("tmt0", 1.30),
        }
    )
    assert decision["winner"] == "window"
    assert "parity FAIL" in decision["rejected"]["hybrid"]["why_not_winner"]


def test_decision_unmeasured_parity_is_not_a_pass():
    # A contracted parity check that was never reported is PENDING, never pass.
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.20),
            "hybrid": _entry("hybrid", 1.10, parity={}),
            "tmt0": _entry("tmt0", 1.30),
        }
    )
    assert decision["winner"] == "window"
    assert "parity PENDING" in decision["rejected"]["hybrid"]["why_not_winner"]


def test_decision_tie_goes_to_faster_arm():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.10, train_tok_s=10_000.0),
            "hybrid": _entry("hybrid", 1.10, train_tok_s=20_000.0),
            "tmt0": _entry("tmt0", 1.30),
        }
    )
    assert decision["winner"] == "hybrid"
    assert decision["tie_broken_by_speed"] is True
    assert "slower" in decision["rejected"]["window"]["why_not_winner"]


def test_decision_pending_mx150_declares_no_winner():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.20, include_mx150=False),
            "hybrid": _entry("hybrid", 1.10, include_mx150=False),
            "tmt0": _entry("tmt0", 1.30, include_mx150=False),
        }
    )
    assert decision["status"] == "PENDING"
    assert decision["winner"] is None
    assert all(
        "MX150" in reason
        for row in decision["rejected"].values()
        for reason in row["reasons"]
    )


# ---------------------------------------------------------------------------
# throughput guard
# ---------------------------------------------------------------------------
def test_throughput_guard_caps_slow_arm_c(monkeypatch):
    _install_fake(
        monkeypatch,
        {
            "window": _raw("window", 1.30, train_tok_s=10_000.0),
            "hybrid": _raw("hybrid", 1.20, train_tok_s=9_000.0),
            "tmt0": _raw("tmt0", 1.10, train_tok_s=500.0),  # ~20x slower
        },
    )
    artifact = bakeoff.run_bakeoff(_settings())
    guard = artifact["throughput_guard"]

    assert guard["status"] == "MEASURED"
    assert guard["triggered"] is True
    # the cap is published: 3x the slowest other arm's projected wall clock
    assert guard["slowest_other_arm"] == "hybrid"
    assert guard["cap_s"] == pytest.approx(3.0 * guard["matched_tokens"] / 9_000.0)
    # Arm C ran fewer tokens, marked as such
    assert guard["arm_c"]["truncated"] is True
    assert guard["arm_c"]["tokens"] < guard["matched_tokens"]
    c_entry = artifact["screening"]["arms"]["tmt0"]
    assert c_entry["tokens_capped"] is True
    assert c_entry["steps"] == guard["arm_c"]["steps"] < guard["matched_steps"]
    assert "cap" in guard["arm_c"]["reason"]
    # the other arms kept the full matched budget
    for arm in ("window", "hybrid"):
        entry = artifact["screening"]["arms"][arm]
        assert entry["steps"] == guard["matched_steps"]
        assert entry["tokens_capped"] is False
    assert artifact["matching"]["arm_c_capped"] is True


def test_throughput_guard_does_not_cap_when_balanced(monkeypatch):
    _install_fake(
        monkeypatch,
        {
            "window": _raw("window", 1.20, train_tok_s=10_000.0),
            "hybrid": _raw("hybrid", 1.10, train_tok_s=9_500.0),
            "tmt0": _raw("tmt0", 1.30, train_tok_s=8_000.0),
        },
    )
    artifact = bakeoff.run_bakeoff(_settings())
    guard = artifact["throughput_guard"]
    assert guard["triggered"] is False
    assert guard["arm_c"]["tokens"] == guard["matched_tokens"]
    assert artifact["screening"]["arms"]["tmt0"]["tokens_capped"] is False


# ---------------------------------------------------------------------------
# artefact contract: every arm, every field, PENDING marked
# ---------------------------------------------------------------------------
def test_artifact_contains_every_arm_with_all_metric_fields(monkeypatch, tmp_path):
    _install_fake(
        monkeypatch,
        {
            arm: _raw(arm, 1.2, include_mx150=False, parity={})
            for arm in bakeoff.BAKEOFF_ARMS
        },
    )
    out = tmp_path / "results" / "bakeoff.json"
    artifact = bakeoff.run_bakeoff(_settings(out=out, write=True))
    loaded = json.loads(out.read_text(encoding="utf-8"))

    for arm in bakeoff.BAKEOFF_ARMS:
        entry = loaded["screening"]["arms"][arm]
        for name in bakeoff.METRIC_FIELDS:
            assert name in entry, f"{arm} lacks metric field {name}"
            metric = entry[name]
            assert set(metric) >= {"status", "value", "reason", "command"}
        # measured fields keep their values
        assert entry["bpb"]["status"] == "MEASURED"
        assert entry["bpb"]["value"] == pytest.approx(1.2)
        assert entry["bpb_se"]["status"] == "MEASURED"
        assert entry["train_tok_s"]["status"] == "MEASURED"
        # MX150 fields are PENDING with the exact rima command, never omitted
        for name in bakeoff.MX150_FIELDS:
            metric = entry[name]
            assert metric["status"] == "PENDING"
            assert metric["value"] is None
            assert metric["reason"]
            assert "ssh baku@rima" in metric["command"]
            assert "tools/run_bakeoff.py" in metric["command"]
        assert entry["bytes_seen"]["status"] == "PENDING"
        assert entry["bytes_seen"]["reason"]
        # parity is present for every arm: n/a for window, PENDING for the rest
        expected = "NOT_APPLICABLE" if arm == "window" else "PENDING"
        assert entry["parity"]["status"] == expected
        assert entry["parity_pass"] is None

    # the unmeasured MX150 fields mean no winner can be locked
    assert loaded["decision"]["winner"] is None
    assert loaded["decision_status"] == "PENDING"
    assert loaded["seed2_rerun"] is None
    assert artifact["decision"]["status"] == loaded["decision"]["status"]


# ---------------------------------------------------------------------------
# seed-2 winner rerun
# ---------------------------------------------------------------------------
def test_winner_gets_seed2_rerun_confirmed(monkeypatch):
    calls: list = []
    _install_fake(
        monkeypatch,
        {
            "window": _raw("window", 1.30),
            "hybrid": _raw("hybrid", 1.10),
            "tmt0": _raw("tmt0", 1.20),
        },
        calls=calls,
    )
    artifact = bakeoff.run_bakeoff(_settings())
    winner = artifact["decision"]["winner"]
    assert winner == "hybrid"

    rerun = artifact["seed2_rerun"]
    assert rerun["arm"] == winner
    assert rerun["seed"] == bakeoff.QUICK.winner_seed == 2
    assert rerun["confirmation"]["status"] == "CONFIRMED"
    assert artifact["decision_status"] == "LOCKED"

    rerun_calls = [cfg for cfg in calls if cfg.seed == 2]
    assert len(rerun_calls) == 1
    assert rerun_calls[0].arm == winner
    assert all(cfg.seed == bakeoff.QUICK.screening_seed for cfg in calls if cfg.seed != 2)


def test_seed2_regression_marks_decision_provisional(monkeypatch):
    def hybrid(cfg):
        return _raw("hybrid", 1.10 if cfg.seed == bakeoff.QUICK.screening_seed else 1.60)

    _install_fake(
        monkeypatch,
        {"window": _raw("window", 1.30), "hybrid": hybrid, "tmt0": _raw("tmt0", 1.40)},
    )
    artifact = bakeoff.run_bakeoff(_settings())
    assert artifact["decision"]["winner"] == "hybrid"
    assert artifact["seed2_rerun"]["confirmation"]["status"] == "NOT_CONFIRMED"
    assert artifact["decision_status"] == "PROVISIONAL"


# ---------------------------------------------------------------------------
# robustness: one failing arm does not lose the others
# ---------------------------------------------------------------------------
def test_failed_arm_is_recorded_not_crashing(monkeypatch):
    def boom(cfg):
        raise RuntimeError("no tmt0 kernel")

    _install_fake(
        monkeypatch,
        {"window": _raw("window", 1.20), "hybrid": _raw("hybrid", 1.10), "tmt0": boom},
    )
    artifact = bakeoff.run_bakeoff(_settings())

    entry = artifact["screening"]["arms"]["tmt0"]
    assert entry["train_status"] == "FAILED"
    assert "RuntimeError" in entry["error"]
    assert entry["bpb"]["status"] == "PENDING"
    # a failed probe cannot cap the guard arm, and it says so
    assert artifact["throughput_guard"]["status"] == "PENDING"
    assert artifact["throughput_guard"]["triggered"] is None
    # the other arms still produced a decision
    assert artifact["decision"]["winner"] == "hybrid"
