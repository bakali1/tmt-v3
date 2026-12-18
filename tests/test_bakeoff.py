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

import hashlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import run_bakeoff as bakeoff  # noqa: E402
from tmt3.train import pretrain, sync_hook  # noqa: E402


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
    se: float | None = 0.01,
    train_tok_s: float = 10_000.0,
    inference_tok_s: float = 20.0,
    p99_ms: float = 100.0,
    vram_mb: float = 1500.0,
    parity: dict | None = None,
    dtype: str | None = None,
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
    if dtype is not None:
        raw["dtype"] = dtype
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
# decision rule: a bpb difference inside the combined SE is not a bpb win
# ---------------------------------------------------------------------------
def test_decision_within_combined_se_resolves_by_speed():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.101, se=0.01, train_tok_s=20_000.0),
            "hybrid": _entry("hybrid", 1.100, se=0.01, train_tok_s=10_000.0),
            "tmt0": _entry("tmt0", 1.300),
        }
    )
    # 0.001 bpb apart, inside sqrt(0.01^2 + 0.01^2) ~ 0.0141: not a bpb win.
    assert decision["winner"] == "window"
    assert decision["tie_broken_by_speed"] is True
    comparison = decision["bpb_tie_break"]["comparisons"]["window"]
    assert comparison["bpb_diff"] == pytest.approx(0.001)
    assert comparison["bpb_se"] == pytest.approx(0.01)
    assert comparison["best_bpb_se"] == pytest.approx(0.01)
    assert comparison["combined_se"] == pytest.approx(math.sqrt(2) * 0.01)
    assert comparison["within_combined_se"] is True
    assert set(decision["bpb_tie_break"]["tied_within_combined_se"]) == {
        "window",
        "hybrid",
    }


def test_decision_beyond_combined_se_resolves_by_bpb():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.13, se=0.01, train_tok_s=20_000.0),
            "hybrid": _entry("hybrid", 1.10, se=0.01, train_tok_s=10_000.0),
            "tmt0": _entry("tmt0", 1.30),
        }
    )
    # 0.03 bpb apart, beyond the combined SE: the slower arm still wins on bpb.
    assert decision["winner"] == "hybrid"
    assert decision["tie_broken_by_speed"] is False
    comparison = decision["bpb_tie_break"]["comparisons"]["window"]
    assert comparison["bpb_diff"] == pytest.approx(0.03)
    assert comparison["within_combined_se"] is False


def test_decision_equal_speed_inside_noise_is_reported_as_speed_tie():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.101, se=0.01, train_tok_s=10_000.0),
            "hybrid": _entry("hybrid", 1.100, se=0.01, train_tok_s=10_000.0),
            "tmt0": _entry("tmt0", 1.300),
        }
    )
    assert decision["winner"] == "window"  # deterministic: first in arm order
    assert set(decision["bpb_tie_break"]["speed_tie"]) == {"window", "hybrid"}
    assert "arm order" in decision["reason"]
    assert "arm order" in decision["rejected"]["hybrid"]["why_not_winner"]


def test_decision_without_se_falls_back_to_exact_tie():
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.10, se=None, train_tok_s=10_000.0),
            "hybrid": _entry("hybrid", 1.10, se=None, train_tok_s=20_000.0),
            "tmt0": _entry("tmt0", 1.30),
        }
    )
    comparison = decision["bpb_tie_break"]["comparisons"]["window"]
    assert comparison["combined_se"] is None
    assert comparison["within_combined_se"] is True
    assert decision["winner"] == "hybrid"


def test_trainer_tok_per_s_alias_feeds_the_speed_tie_break():
    raw = _raw("window", 1.10)
    raw.pop("train_tok_s")
    raw["tok_per_s"] = 12_345.0  # the frozen trainer's field name
    entry = bakeoff.normalize_metrics(raw, "window")
    assert entry["train_tok_s"]["status"] == "MEASURED"
    assert entry["train_tok_s"]["value"] == pytest.approx(12_345.0)


def test_speed_tie_break_is_train_tok_s_never_inference_tok_s():
    # hybrid serves faster (inference) but trains slower: the locked tie-break
    # is train_tok_s, so window wins and inference speed never decides it.
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.10, train_tok_s=20_000.0, inference_tok_s=20.0),
            "hybrid": _entry("hybrid", 1.10, train_tok_s=10_000.0, inference_tok_s=90.0),
        }
    )
    assert bakeoff.SPEED_TIE_BREAK_METRIC == "train_tok_s"
    assert decision["tie_broken_by_speed"] is True
    assert decision["winner"] == "window"
    assert "slower" in decision["rejected"]["hybrid"]["why_not_winner"]


def test_tie_comparison_uses_one_reference_so_noise_cannot_chain():
    # A~B and B~C are each inside the combined SE, but A and C are far apart:
    # comparing every arm with best_arm (A) keeps C out of the tie.
    arms = {
        "window": _entry("window", 1.100, se=0.01),
        "hybrid": _entry("hybrid", 1.112, se=0.01),
        "tmt0": _entry("tmt0", 1.124, se=0.01),
    }
    combined = math.hypot(0.01, 0.01)
    assert abs(1.112 - 1.124) <= combined  # B~C pairwise
    decision = bakeoff.decide(arms)
    assert decision["bpb_tie_break"]["best_arm"] == "window"
    assert decision["bpb_tie_break"]["tied_within_combined_se"] == ["window", "hybrid"]
    assert "tmt0" not in decision["bpb_tie_break"]["tied_within_combined_se"]
    comparison = decision["bpb_tie_break"]["comparisons"]["tmt0"]
    assert comparison["best_bpb"] == pytest.approx(1.100)
    assert comparison["within_combined_se"] is False


# ---------------------------------------------------------------------------
# dtype-aware parity tolerance (fp32 1e-4, fp16/bfloat16 1e-3)
# ---------------------------------------------------------------------------
def test_parity_tolerance_is_dtype_aware():
    assert bakeoff.parity_tolerance("float32") == 1e-4
    assert bakeoff.parity_tolerance("fp32") == 1e-4
    assert bakeoff.parity_tolerance("float16") == 1e-3
    assert bakeoff.parity_tolerance("fp16-amp") == 1e-3
    assert bakeoff.parity_tolerance("bfloat16") == 1e-3


def test_fp16_arm_at_5e_4_is_eligible_but_fp32_arm_is_not():
    raw16 = _raw(
        "hybrid", 1.10, parity={"chunkwise_vs_sequential": 5e-4}, dtype="float16"
    )
    entry16 = bakeoff.normalize_metrics(raw16, "hybrid")
    check16 = entry16["parity"]["checks"]["chunkwise_vs_sequential"]
    assert check16["tol"] == pytest.approx(1e-3)
    assert check16["tol_source"] == "dtype-aware default (float16)"
    assert check16["pass"] is True
    assert bakeoff.arm_eligibility(entry16)["eligible"] is True

    raw32 = _raw("hybrid", 1.10, parity={"chunkwise_vs_sequential": 5e-4})
    entry32 = bakeoff.normalize_metrics(raw32, "hybrid")
    check32 = entry32["parity"]["checks"]["chunkwise_vs_sequential"]
    assert check32["tol"] == pytest.approx(1e-4)
    assert check32["tol_source"] == "dtype-aware default (float32)"
    assert check32["pass"] is False
    eligibility32 = bakeoff.arm_eligibility(entry32)
    assert eligibility32["eligible"] is False
    assert "parity FAIL" in "; ".join(eligibility32["reasons"])


def test_precision_field_fp16_amp_maps_to_fp16_tolerance():
    raw = _raw("hybrid", 1.10, parity={"chunkwise_vs_sequential": 5e-4})
    raw["precision"] = "fp16-amp"  # train_arm reports precision, not dtype
    entry = bakeoff.normalize_metrics(raw, "hybrid")
    assert entry["parity"]["dtype"] == "float16"
    assert entry["parity"]["dtype_source"] == "train_arm.precision='fp16-amp'"
    assert entry["parity"]["checks"]["chunkwise_vs_sequential"]["tol"] == pytest.approx(
        1e-3
    )


def test_explicit_parity_override_is_honoured_and_recorded():
    raw = _raw("hybrid", 1.10, parity={"chunkwise_vs_sequential": 5e-4})
    raw["parity_tol"] = {"chunkwise_vs_sequential": 1e-3}
    entry = bakeoff.normalize_metrics(raw, "hybrid")
    check = entry["parity"]["checks"]["chunkwise_vs_sequential"]
    assert check["tol"] == pytest.approx(1e-3)
    assert check["tol_source"] == "arm override (train_arm.parity_tol)"
    assert check["pass"] is True

    # a settings-level override wins over the dtype default, and says so
    entry = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10, parity={"chunkwise_vs_sequential": 5e-4}),
        "hybrid",
        tol=1e-3,
    )
    check = entry["parity"]["checks"]["chunkwise_vs_sequential"]
    assert check["tol"] == pytest.approx(1e-3)
    assert check["tol_source"] == "settings override (BakeoffSettings.parity_tol)"
    assert check["pass"] is True


def test_run_bakeoff_records_dtype_aware_parity(monkeypatch):
    _install_fake(
        monkeypatch,
        {
            "window": _raw("window", 1.30),
            # fp16 chunkwise arm at 5e-4: eligible only under the 1e-3 default
            "hybrid": _raw(
                "hybrid",
                1.10,
                parity={"chunkwise_vs_sequential": 5e-4},
                dtype="float16",
            ),
            "tmt0": _raw("tmt0", 1.20),
        },
    )
    artifact = bakeoff.run_bakeoff(_settings())
    assert artifact["parity_tolerances"]["settings_override"] is None
    assert artifact["parity_tolerances"]["dtype_defaults"]["float16"] == 1e-3
    hybrid = artifact["screening"]["arms"]["hybrid"]
    assert hybrid["parity"]["dtype"] == "float16"
    assert hybrid["parity_pass"] is True
    assert "hybrid" in artifact["decision"]["eligible"]


# ---------------------------------------------------------------------------
# TMT0 parity contract: within-layer gates, end-to-end is priced
# (LOCKED 2026-12-17; unified plan §4.4 / F7)
# ---------------------------------------------------------------------------
def _tmt0_entry(within_layer: float, end_to_end: float = 0.19) -> dict:
    """Normalized TMT0 entry: bpb + MX150 fields present, split parity."""
    raw = _raw(
        "tmt0",
        1.20,
        parity={
            "trace_vs_bptt": {
                "within_layer": within_layer,
                "end_to_end": end_to_end,
            }
        },
    )
    return bakeoff.normalize_metrics(raw, "tmt0")


def test_tmt0_priced_end_to_end_does_not_disqualify():
    """within-layer 2e-7 is the gate; end-to-end 0.19 is priced, not a failure."""
    entry = _tmt0_entry(within_layer=2e-7, end_to_end=0.19)
    parity = entry["parity"]
    assert parity["pass"] is True
    assert parity["status"] == "MEASURED"  # the tool's PASS verdict
    assert bakeoff._fmt_parity(entry) == "pass"
    within = parity["checks"]["trace_vs_bptt_within_layer"]
    assert within["gated"] is True
    assert within["tol"] == pytest.approx(1e-4)
    priced = parity["checks"]["trace_vs_bptt_end_to_end"]
    assert priced["priced"] is True
    assert priced["gated"] is False
    assert priced["pass"] is None
    assert priced["tol"] is None
    assert priced["value"] == pytest.approx(0.19)
    assert bakeoff.arm_eligibility(entry)["eligible"] is True


def test_tmt0_within_layer_failure_still_disqualifies():
    """within-layer 1e-3 > the fp32 1e-4 gate: parity FAIL, arm ineligible."""
    entry = _tmt0_entry(within_layer=1e-3, end_to_end=0.19)
    parity = entry["parity"]
    assert parity["status"] == "FAIL"
    assert parity["pass"] is False
    eligibility = bakeoff.arm_eligibility(entry)
    assert eligibility["eligible"] is False
    assert any("parity FAIL" in reason for reason in eligibility["reasons"])
    assert any(
        "trace_vs_bptt_within_layer" in reason for reason in eligibility["reasons"]
    )
    # the priced number is still recorded
    assert parity["checks"]["trace_vs_bptt_end_to_end"]["value"] == pytest.approx(0.19)


def test_delta_parity_failure_still_disqualifies():
    """The delta gate is unchanged by pricing: a wrong chunkwise fails."""
    entry = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10, parity={"chunkwise_vs_sequential": 1e-2}), "hybrid"
    )
    assert entry["parity"]["status"] == "FAIL"
    assert entry["parity"]["pass"] is False
    assert bakeoff.arm_eligibility(entry)["eligible"] is False


def test_artifact_records_the_priced_end_to_end(monkeypatch, tmp_path):
    """The artefact (JSON + table) keeps the priced number visible."""
    _install_fake(
        monkeypatch,
        {
            "window": _raw("window", 1.30),
            "hybrid": _raw("hybrid", 1.10),
            "tmt0": _raw(
                "tmt0",
                1.20,
                parity={
                    "trace_vs_bptt": {"within_layer": 2e-7, "end_to_end": 0.19}
                },
            ),
        },
    )
    out = tmp_path / "bakeoff.json"
    artifact = bakeoff.run_bakeoff(_settings(out=out, write=True))
    loaded = json.loads(out.read_text(encoding="utf-8"))

    tmt0 = artifact["screening"]["arms"]["tmt0"]
    assert tmt0["parity_pass"] is True
    assert "tmt0" in artifact["decision"]["eligible"]
    priced = tmt0["parity"]["checks"]["trace_vs_bptt_end_to_end"]
    assert priced["priced"] is True
    assert priced["gated"] is False
    assert priced["value"] == pytest.approx(0.19)
    # the JSON artefact keeps it too
    json_priced = loaded["screening"]["arms"]["tmt0"]["parity"]["checks"][
        "trace_vs_bptt_end_to_end"
    ]
    assert json_priced["priced"] is True
    assert json_priced["gated"] is False
    assert json_priced["value"] == pytest.approx(0.19)
    # ... and the printed table, not hidden
    assert "trace_vs_bptt_end_to_end=0.19" in bakeoff.format_table(artifact)


# ---------------------------------------------------------------------------
# non-finite metrics: measured, never a pass, never a crash
# ---------------------------------------------------------------------------
def test_non_finite_bpb_is_ineligible_with_a_nonfinite_reason_not_pending():
    entry = _entry("hybrid", float("nan"))
    assert entry["bpb"]["status"] == "NONFINITE"
    assert entry["bpb"]["value"] is None
    assert entry["bpb"]["raw_value"] == "nan"
    assert "non-finite" in entry["bpb"]["reason"]

    eligibility = bakeoff.arm_eligibility(entry)
    assert eligibility["eligible"] is False
    assert eligibility["pending"] is False  # measured and non-finite: not PENDING
    assert any("bpb non-finite" in reason for reason in eligibility["reasons"])


def test_nan_inference_metrics_never_pass_the_floor_or_cap():
    # nan < 15 is False and nan > 200 is False: the old code read that as PASS.
    nan_tok_s = _entry("window", 1.20, inference_tok_s=float("nan"))
    assert nan_tok_s["inference_tok_s"]["status"] == "NONFINITE"
    eligibility = bakeoff.arm_eligibility(nan_tok_s)
    assert eligibility["eligible"] is False
    assert any("inference tok/s non-finite" in r for r in eligibility["reasons"])

    nan_p99 = _entry("window", 1.20, p99_ms=float("nan"))
    assert nan_p99["inference_p99_ms"]["status"] == "NONFINITE"
    eligibility = bakeoff.arm_eligibility(nan_p99)
    assert eligibility["eligible"] is False
    assert any("p99 non-finite" in r for r in eligibility["reasons"])

    # +inf is non-finite too: it would pass the floor numerically, so it must
    # be rejected as an invalid measurement, not accepted.
    inf_tok_s = _entry("window", 1.20, inference_tok_s=float("inf"))
    assert inf_tok_s["inference_tok_s"]["status"] == "NONFINITE"
    assert bakeoff.arm_eligibility(inf_tok_s)["eligible"] is False


def test_nan_bpb_arm_never_wins_and_decide_never_raises():
    decision = bakeoff.decide({"hybrid": _entry("hybrid", float("nan"))})
    assert decision["winner"] is None
    assert decision["status"] == "NO_ELIGIBLE_ARM"
    assert decision["tied_on_bpb"] == []

    # a NaN arm does not poison the other arms' decision either
    decision = bakeoff.decide(
        {
            "window": _entry("window", 1.20),
            "hybrid": _entry("hybrid", float("nan")),
        }
    )
    assert decision["winner"] == "window"
    assert decision["rejected"]["hybrid"]["eligible"] is False


def test_overnight_smoke_nan_hybrid_is_no_eligible_arm_not_a_crash():
    """The exact overnight case: window p99 FAIL, tmt0 tok/s FAIL, hybrid NaN bpb.

    Only hybrid was left eligible under the injected MX150 floor, and its NaN
    bpb made every ``within_combined_se`` False -> empty tied -> ``max()`` crash.
    """
    arms = {
        "window": _entry("window", 1.30, inference_tok_s=45.03, p99_ms=317.6),
        "hybrid": _entry("hybrid", float("nan"), inference_tok_s=34.48, p99_ms=105.1),
        "tmt0": _entry("tmt0", 1.20, inference_tok_s=10.03, p99_ms=145.6),
    }
    decision = bakeoff.decide(arms)  # must not raise
    assert decision["status"] in ("NO_ELIGIBLE_ARM", "PENDING")
    assert decision["status"] == "NO_ELIGIBLE_ARM"  # every field was measured
    assert decision["winner"] is None
    assert decision["eligible"] == []
    rejected = decision["rejected"]
    assert rejected["window"]["eligible"] is False and any(
        "p99" in r and "cap" in r for r in rejected["window"]["reasons"]
    )
    assert rejected["tmt0"]["eligible"] is False and any(
        "floor" in r for r in rejected["tmt0"]["reasons"]
    )
    assert rejected["hybrid"]["eligible"] is False and any(
        "bpb non-finite" in r for r in rejected["hybrid"]["reasons"]
    )


def test_bpb_comparison_never_builds_a_nan_combined_se():
    entry = _entry("window", 1.10, se=float("nan"), train_tok_s=10_000.0)
    best = _entry("hybrid", 1.10, se=float("nan"), train_tok_s=20_000.0)
    comparison = bakeoff._bpb_comparison(entry, best)
    assert comparison["combined_se"] is None
    assert comparison["within_combined_se"] is True
    assert "exact" in comparison["rule"]
    # the decision still resolves the tie by speed, without a NaN comparison
    decision = bakeoff.decide({"window": entry, "hybrid": best})
    assert decision["winner"] == "hybrid"

    not_comparable = bakeoff._bpb_comparison(_entry("window", float("nan")), best)
    assert not_comparable["bpb"] is None
    assert not_comparable["within_combined_se"] is False
    assert "not comparable" in not_comparable["rule"]


def test_confirm_rerun_non_finite_bpb_is_never_confirmed():
    confirmation = bakeoff.confirm_rerun(
        _entry("hybrid", 1.10), _entry("hybrid", float("nan"))
    )
    assert confirmation["status"] == "NOT_CONFIRMED"
    assert confirmation["confirmed"] is False

    confirmation = bakeoff.confirm_rerun(
        _entry("hybrid", float("nan")), _entry("hybrid", 1.10)
    )
    assert confirmation["status"] == "NOT_CONFIRMED"
    assert confirmation["confirmed"] is False
    assert any("screening bpb non-finite" in r for r in confirmation["reasons"])


def test_run_bakeoff_seed2_nan_rerun_is_provisional_not_confirmed(monkeypatch):
    def hybrid(cfg):
        return _raw(
            "hybrid",
            1.10 if cfg.seed == bakeoff.QUICK.screening_seed else float("nan"),
        )

    _install_fake(
        monkeypatch,
        {"window": _raw("window", 1.30), "hybrid": hybrid, "tmt0": _raw("tmt0", 1.20)},
    )
    artifact = bakeoff.run_bakeoff(_settings())
    assert artifact["decision"]["winner"] == "hybrid"
    assert artifact["seed2_rerun"]["confirmation"]["status"] == "NOT_CONFIRMED"
    assert artifact["decision_status"] == "PROVISIONAL"


def test_priced_parity_non_finite_is_visible_but_never_gates():
    raw = _raw(
        "tmt0",
        1.20,
        parity={"trace_vs_bptt": {"within_layer": 1e-6, "end_to_end": float("inf")}},
    )
    entry = bakeoff.normalize_metrics(raw, "tmt0")
    priced = entry["parity"]["checks"]["trace_vs_bptt_end_to_end"]
    assert priced["priced"] is True
    assert priced["gated"] is False
    assert priced["pass"] is None
    assert priced["value"] is None
    assert priced["raw_value"] == "inf"
    assert "non-finite" in priced["reason"]
    # priced never gates: within-layer still passes and the arm is eligible
    assert entry["parity"]["pass"] is True
    assert bakeoff.arm_eligibility(entry)["eligible"] is True
    assert "trace_vs_bptt_end_to_end=NF(inf)" in bakeoff._fmt_priced_parity(entry)


def test_non_finite_metrics_are_written_as_strict_json(monkeypatch, tmp_path):
    _install_fake(
        monkeypatch,
        {
            "window": _raw("window", 1.30),
            "hybrid": _raw(
                "hybrid",
                float("nan"),
                se=float("nan"),
                inference_tok_s=float("nan"),
            ),
            "tmt0": _raw("tmt0", 1.20),
        },
    )
    out = tmp_path / "bakeoff.json"
    artifact = bakeoff.run_bakeoff(_settings(out=out, write=True))

    def reject(constant):
        raise AssertionError(f"non-strict JSON constant {constant!r}")

    loaded = json.loads(out.read_text(encoding="utf-8"), parse_constant=reject)
    hybrid = loaded["screening"]["arms"]["hybrid"]
    assert hybrid["bpb"]["status"] == "NONFINITE"
    assert hybrid["bpb"]["value"] is None
    assert hybrid["bpb"]["raw_value"] == "nan"
    assert hybrid["bpb_se"]["status"] == "NONFINITE"
    assert hybrid["inference_tok_s"]["status"] == "NONFINITE"
    # the table shows the marker instead of crashing or claiming PENDING
    table = bakeoff.format_table(artifact)
    assert "NF(nan)" in table
    # and a decision is still produced
    assert loaded["decision"]["winner"] == "tmt0"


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


def _raw_with_speed_key(
    arm: str, bpb: float, speed: float | None, *, key: str = "tok_per_s", **kwargs
) -> dict:
    """A train_arm metrics dict whose only speed metric is ``key``."""
    raw = _raw(arm, bpb, **kwargs)
    raw.pop("train_tok_s")
    if speed is not None:
        raw[key] = speed
    return raw


def test_probe_uses_train_arm_tok_per_s_alias_not_wall_clock(monkeypatch):
    # train_arm reports "tok_per_s" (the steady-state training loop rate),
    # never "train_tok_s": the probe must resolve the alias instead of falling
    # back to tokens / whole-call wall clock (which spans eval, checkpoints and
    # startup too).
    _install_fake(monkeypatch, {"hybrid": {"tok_per_s": 12_930.0}})
    probe = bakeoff.probe_arm(
        "hybrid", bakeoff.base_config(_settings()), None, steps=4
    )

    assert probe["status"] == "MEASURED"
    assert probe["tok_s"] == pytest.approx(12_930.0)
    assert probe["tok_s_source"] == "train_tok_s"


def test_probe_prefers_canonical_train_tok_s_when_both_keys_present(monkeypatch):
    _install_fake(
        monkeypatch, {"window": {"train_tok_s": 5_000.0, "tok_per_s": 1.0}}
    )
    probe = bakeoff.probe_arm(
        "window", bakeoff.base_config(_settings()), None, steps=2
    )

    assert probe["tok_s"] == pytest.approx(5_000.0)


def test_probe_falls_back_to_wall_clock_only_without_a_speed_metric(monkeypatch):
    _install_fake(monkeypatch, {"window": {"bpb": 1.2}})
    probe = bakeoff.probe_arm(
        "window", bakeoff.base_config(_settings()), None, steps=3
    )

    assert probe["status"] == "MEASURED"
    assert probe["tok_s_source"] == "wall_clock"
    assert probe["tok_s"] == pytest.approx(probe["tokens"] / probe["wall_s"])


def test_throughput_guard_cap_uses_tok_per_s_alias(monkeypatch):
    # Only the alias train_arm actually emits: the cap must come from those
    # steady-state rates, not from whole-call wall-clock fallbacks.
    _install_fake(
        monkeypatch,
        {
            "window": _raw_with_speed_key("window", 1.30, 10_000.0),
            "hybrid": _raw_with_speed_key("hybrid", 1.20, 9_000.0),
            "tmt0": _raw_with_speed_key("tmt0", 1.10, 500.0),
        },
    )
    artifact = bakeoff.run_bakeoff(_settings())
    guard = artifact["throughput_guard"]

    assert guard["status"] == "MEASURED"
    assert guard["triggered"] is True
    assert guard["slowest_other_arm"] == "hybrid"
    assert guard["cap_s"] == pytest.approx(
        bakeoff.THROUGHPUT_CAP_RATIO * guard["matched_tokens"] / 9_000.0
    )
    assert guard["arm_c"]["tok_s"] == pytest.approx(500.0)
    assert guard["arm_c"]["projected_s"] == pytest.approx(
        guard["matched_tokens"] / 500.0
    )
    assert guard["arm_c"]["truncated"] is True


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


def test_confirm_rerun_seed_mismatch_is_not_confirmed():
    shape = bakeoff.arm_shape(bakeoff.QUICK, "hybrid")
    screening = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10), "hybrid", seed=0, shape=shape
    )
    rerun = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10), "hybrid", seed=3, shape=shape
    )
    confirmation = bakeoff.confirm_rerun(screening, rerun, expected_seed=2)
    assert confirmation["status"] == "NOT_CONFIRMED"
    assert confirmation["seed_check"]["ok"] is not True
    assert any("seed" in reason for reason in confirmation["reasons"])


def test_confirm_rerun_replaying_the_screening_seed_is_not_confirmed():
    shape = bakeoff.arm_shape(bakeoff.QUICK, "hybrid")
    screening = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10), "hybrid", seed=2, shape=shape
    )
    rerun = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10), "hybrid", seed=2, shape=shape
    )
    confirmation = bakeoff.confirm_rerun(screening, rerun, expected_seed=2)
    assert confirmation["status"] == "NOT_CONFIRMED"
    assert any("not an independent rerun" in reason for reason in confirmation["reasons"])


def test_confirm_rerun_shape_mismatch_is_not_confirmed():
    screening = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10),
        "hybrid",
        seed=0,
        shape={"arm": "hybrid", "d_model": 640, "n_heads": 10, "head_dim": 64},
    )
    rerun = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10),
        "hybrid",
        seed=2,
        shape={"arm": "hybrid", "d_model": 640, "n_heads": 8, "head_dim": 80},
    )
    confirmation = bakeoff.confirm_rerun(screening, rerun, expected_seed=2)
    assert confirmation["status"] == "NOT_CONFIRMED"
    differences = confirmation["shape_check"]["differences"]
    assert any("n_heads" in difference for difference in differences)
    assert any("head_dim" in difference for difference in differences)


def test_confirm_rerun_null_se_requires_the_explicit_opt_in():
    shape = bakeoff.arm_shape(bakeoff.QUICK, "hybrid")
    screening = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10, se=None), "hybrid", seed=0, shape=shape
    )
    rerun = bakeoff.normalize_metrics(
        _raw("hybrid", 1.10, se=None), "hybrid", seed=2, shape=shape
    )

    strict = bakeoff.confirm_rerun(screening, rerun, expected_seed=2)
    assert strict["status"] == "PENDING"
    assert strict["tolerance"] is None
    assert strict["fallback_tolerance_allowed"] is False
    assert "--allow-seed2-fallback-tol" in strict["tolerance_source"]
    assert any("bpb_se" in reason for reason in strict["pending_reasons"])

    opted_in = bakeoff.confirm_rerun(
        screening, rerun, expected_seed=2, allow_fallback_tol=True
    )
    assert opted_in["status"] == "CONFIRMED"
    assert opted_in["tolerance"] == pytest.approx(bakeoff.SEED2_BPB_TOL)
    assert opted_in["fallback_tolerance_allowed"] is True
    assert "--allow-seed2-fallback-tol" in opted_in["tolerance_source"]


def test_run_bakeoff_records_the_seed2_fallback_opt_in(monkeypatch):
    _install_fake(monkeypatch, _three_arms())
    artifact = bakeoff.run_bakeoff(_settings(allow_seed2_fallback_tol=True))
    assert artifact["provenance"]["allow_seed2_fallback_tol"] is True
    assert artifact["seed2_rerun"]["confirmation"]["fallback_tolerance_allowed"] is True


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


# ---------------------------------------------------------------------------
# --data: sorted deterministic directory expansion + provenance
# ---------------------------------------------------------------------------
def _write_corpus(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "b.txt").write_bytes(b"bravo-bytes")
    (root / "a.txt").write_bytes(b"alpha")
    (root / "sub").mkdir()
    (root / "sub" / "c.txt").write_bytes(b"charlie")
    total = len(b"alpha") + len(b"bravo-bytes") + len(b"charlie")
    manifest = {
        "name": "corpus-sample",
        "seed": 0,
        "total_bytes": total,
        "files": {"a.txt": "x", "b.txt": "y", "sub/c.txt": "z"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_resolve_data_directory_is_sorted_deterministic_with_provenance(tmp_path):
    root = _write_corpus((tmp_path / "wave2_sample").resolve())
    files, prov = bakeoff.resolve_data([root])

    relative = [path.relative_to(root).as_posix() for path in files]
    assert relative == ["a.txt", "b.txt", "sub/c.txt"]
    assert all(path.is_absolute() for path in files)
    assert prov["status"] == "RESOLVED"
    assert prov["n_files"] == 3
    assert prov["files"] == [str(path) for path in files]
    assert prov["total_bytes"] == len(b"alpha") + len(b"bravo-bytes") + len(b"charlie")
    # manifest.json is metadata: excluded from training, its sha256 recorded
    manifest_path = root / "manifest.json"
    assert prov["excluded"] == [str(manifest_path)]
    assert all(path.name != "manifest.json" for path in files)
    assert len(prov["manifests"]) == 1
    manifest = prov["manifests"][0]
    expected_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert manifest["path"] == str(manifest_path)
    assert manifest["sha256"] == expected_sha
    assert prov["manifest_sha256"] == expected_sha
    assert manifest["matches_expanded_files"] is True
    assert manifest["declared_total_bytes"] == prov["total_bytes"]

    # same input -> same list and provenance, every time
    files_again, prov_again = bakeoff.resolve_data([root])
    assert files_again == files
    assert prov_again == prov

    # a single file is taken as-is
    single, single_prov = bakeoff.resolve_data(root / "a.txt")
    assert single == [root / "a.txt"]
    assert single_prov["total_bytes"] == len(b"alpha")
    assert single_prov["manifests"] == []
    assert single_prov["manifest_sha256"] is None


def test_resolve_data_rejects_missing_empty_and_manifest_only(tmp_path):
    with pytest.raises(FileNotFoundError):
        bakeoff.resolve_data(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no files"):
        bakeoff.resolve_data(empty_dir)

    manifest_only = tmp_path / "manifest_only"
    manifest_only.mkdir()
    (manifest_only / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no files"):
        bakeoff.resolve_data(manifest_only)

    zero = tmp_path / "zero.bin"
    zero.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        bakeoff.resolve_data(zero)

    with pytest.raises(ValueError):
        bakeoff.resolve_data([])


def test_run_bakeoff_records_data_provenance_and_passes_files_through(
    monkeypatch, tmp_path
):
    root = _write_corpus((tmp_path / "corpus").resolve())
    files, prov = bakeoff.resolve_data([root])
    received = []

    def fake_train_arm(cfg, data, sync_hook=None):
        received.append(data)
        bpb = {"window": 1.30, "hybrid": 1.10, "tmt0": 1.20}[cfg.arm]
        return _raw(cfg.arm, bpb)

    monkeypatch.setattr(pretrain, "train_arm", fake_train_arm)
    out = tmp_path / "bakeoff.json"
    artifact = bakeoff.run_bakeoff(
        _settings(data=files, data_provenance=prov, out=out, write=True)
    )
    loaded = json.loads(out.read_text(encoding="utf-8"))

    assert loaded["data"]["status"] == "RESOLVED"
    assert loaded["data"]["files"] == prov["files"]
    assert loaded["data"]["total_bytes"] == prov["total_bytes"]
    manifest = loaded["data"]["manifests"][0]
    assert manifest["sha256"] == hashlib.sha256(
        (root / "manifest.json").read_bytes()
    ).hexdigest()
    assert artifact["data"]["files"] == prov["files"]
    # the opaque payload train_arm receives is exactly the resolved file list
    assert received and all(data == files for data in received)


def test_cli_data_flag_resolves_and_writes_provenance(monkeypatch, tmp_path):
    root = _write_corpus((tmp_path / "corpus").resolve())
    _install_fake(
        monkeypatch,
        {
            "window": _raw("window", 1.30),
            "hybrid": _raw("hybrid", 1.10),
            "tmt0": _raw("tmt0", 1.20),
        },
    )
    out = tmp_path / "bakeoff.json"
    rc = bakeoff.main(["--quick", "--data", str(root), "--out", str(out)])
    assert rc == 0
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["data"]["status"] == "RESOLVED"
    assert [Path(p).relative_to(root).as_posix() for p in loaded["data"]["files"]] == [
        "a.txt",
        "b.txt",
        "sub/c.txt",
    ]
    assert loaded["data"]["manifests"][0]["sha256"] == hashlib.sha256(
        (root / "manifest.json").read_bytes()
    ).hexdigest()


def test_cli_data_missing_path_is_a_clean_error(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        bakeoff.main(
            ["--quick", "--data", str(tmp_path / "missing"), "--no-write"]
        )
    assert excinfo.value.code == 2


# ---------------------------------------------------------------------------
# --measure-inference: the MX150 floor without training
# ---------------------------------------------------------------------------
def _tiny_settings(**overrides):
    defaults = dict(
        arms=bakeoff.BAKEOFF_ARMS,
        # 40 = 4 heads (window/tmt0) x 10 = 10 heads (hybrid) x 4: both divide.
        d_model=40,
        n_layers=2,
        d_ff=64,
        window=8,
        chunk=8,
        n_heads=4,
        seq_len=16,
        inference_prompt_len=4,
        inference_gen_tokens=3,
        inference_repeats=1,
        inference_prompt_seed=7,
        # CPU has no FLA Triton kernel (and no CUDA): allow the recorded
        # reference fallback so the inference measurement itself is exercised.
        allow_fallback=True,
    )
    defaults.update(overrides)
    return _settings(**defaults)


def test_measure_inference_tiny_cpu_reports_floor_without_training(monkeypatch):
    def _no_training(*args, **kwargs):
        raise AssertionError("train_arm must not run in --measure-inference mode")

    monkeypatch.setattr(pretrain, "train_arm", _no_training)
    artifact = bakeoff.measure_inference(_tiny_settings())

    assert artifact["tool"] == "run_bakeoff"
    assert artifact["mode"] == "measure_inference"
    # CPU-only gate: the offline CPU torch has no CUDA device.
    assert artifact["device"] == "cpu"
    assert artifact["device_type"] == "cpu"
    assert artifact["host"]
    assert artifact["date"]
    config = artifact["config"]
    assert config["decode_mode"] == bakeoff.DECODE_MODE == "naive_no_cache"
    assert config["prompt_len"] == 4
    assert config["gen_tokens"] == 3
    assert config["repeats"] == 1
    assert config["prompt_seed"] == 7
    assert config["d_model"] == 40
    assert config["n_layers"] == 2
    assert config["vocab"] == "byte"
    # Locked per-arm heads: hybrid 10, window/tmt0 settings.n_heads (4 here).
    assert config["n_heads"] == {"window": 4, "hybrid": 10, "tmt0": 4}
    assert config["head_dim"] == {"window": 10, "hybrid": 4, "tmt0": 10}
    # The MX150 measurement is FP32 (ArmModel eval, no autocast).
    assert config["precision"] == "fp32"
    # The CPU gate opted into the recorded reference fallback (no FLA here).
    assert config["allow_fallback"] is True

    for arm in bakeoff.BAKEOFF_ARMS:
        record = artifact["arms"][arm]
        assert record["status"] == "MEASURED", record
        assert record["decode_mode"] == "naive_no_cache"
        assert record["generated_tokens"] == 3
        assert math.isfinite(record["inference_tok_s"])
        assert record["inference_tok_s"] > 0
        assert math.isfinite(record["inference_p99_ms"])
        assert record["inference_p99_ms"] > 0
        assert record["vram_mb"] is None
        assert record["vram_mb_reason"]
        assert "cpu" in record["vram_mb_reason"]
        assert record["params"] > 0
        # Kernel provenance per arm: a fallback is recorded, never silent.
        assert record["delta_kernel"]["requested"] == "fla"
        if arm == "hybrid":
            assert record["delta_kernel"]["used"] == "reference"
            assert record["delta_kernel"]["reason"]
        else:
            assert record["delta_kernel"]["used"] is None
            assert "no delta layers" in record["delta_kernel"]["reason"]

    # deterministic in structure (numbers may jitter; assert bounds, not equality)
    again = bakeoff.measure_inference(_tiny_settings())
    assert set(again) == set(artifact)
    for arm in bakeoff.BAKEOFF_ARMS:
        assert set(again["arms"][arm]) == set(artifact["arms"][arm])
        assert again["arms"][arm]["inference_tok_s"] > 0
        assert again["arms"][arm]["inference_p99_ms"] > 0
        assert again["arms"][arm]["vram_mb"] is None


def test_cli_measure_inference_dispatches_without_training(monkeypatch, tmp_path):
    stub = {
        "tool": "run_bakeoff",
        "mode": "measure_inference",
        "device": "mx150",
        "arms": {
            arm: {
                "status": "MEASURED",
                "label": bakeoff.ARM_LABELS[arm],
                "inference_tok_s": 20.0,
                "inference_p99_ms": 100.0,
                "vram_mb": 1000.0,
            }
            for arm in bakeoff.BAKEOFF_ARMS
        },
    }
    seen = {}

    def fake_measure(settings):
        seen["settings"] = settings
        return stub

    monkeypatch.setattr(bakeoff, "measure_inference", fake_measure)
    out = tmp_path / "bakeoff_mx150.json"
    rc = bakeoff.main(
        ["--measure-inference", "--arms", "window", "hybrid", "--out", str(out)]
    )
    assert rc == 0
    settings = seen["settings"]
    assert settings.arms == ("window", "hybrid")
    assert settings.out == out
    assert settings.write is True
    assert settings.precision == "fp32"  # the settings default applies

    # default out for the mode is results/bakeoff_mx150.json
    seen.clear()
    rc = bakeoff.main(["--measure-inference", "--no-write"])
    assert rc == 0
    assert seen["settings"].out == bakeoff.DEFAULT_MX150_OUT
    assert seen["settings"].write is False

    # --data has no meaning in this mode and is refused, not silently ignored
    with pytest.raises(SystemExit) as excinfo:
        bakeoff.main(["--measure-inference", "--data", "x", "--no-write"])
    assert excinfo.value.code == 2


# ---------------------------------------------------------------------------
# --mx150-results: inject the floor before decide()
# ---------------------------------------------------------------------------
def _mx_record(
    tok_s: float = 20.0,
    p99: float = 100.0,
    vram: float = 1500.0,
    decode_mode: str = "stateful_cache",
) -> dict:
    return {
        "status": "MEASURED",
        "arm": "x",
        "error": None,
        "decode_mode": decode_mode,
        "inference_tok_s": tok_s,
        "inference_p99_ms": p99,
        "vram_mb": vram,
    }


def _mx150_config(settings=None, **overrides) -> dict:
    """A measure-inference artefact config matching ``settings`` (QUICK default)."""
    settings = bakeoff.QUICK if settings is None else settings
    heads = {arm: bakeoff.arm_n_heads(settings, arm) for arm in settings.arms}
    config = {
        "arms": list(settings.arms),
        "d_model": settings.d_model,
        "n_layers": settings.n_layers,
        "n_heads": heads,
        "head_dim": {arm: settings.d_model // n for arm, n in heads.items()},
        "seq_len": settings.seq_len,
        "prompt_len": settings.inference_prompt_len,
        "gen_tokens": settings.inference_gen_tokens,
        "repeats": settings.inference_repeats,
        "prompt_seed": settings.inference_prompt_seed,
        "precision": "fp32",
        "decode_mode": "stateful_cache",
        "allow_fallback": False,
    }
    config.update(overrides)
    return config


def _write_mx150(
    path: Path,
    *,
    device: str = "mx150",
    arms: dict | None = None,
    host: str = "rima",
    date: str = "2026-12-17T00:00:00Z",
    decode_mode: str = "stateful_cache",
    mode: str = "measure_inference",
    config: dict | None = None,
    settings=None,
) -> Path:
    if arms is None:
        arms = {arm: _mx_record() for arm in bakeoff.BAKEOFF_ARMS}
    if config is None:
        config = _mx150_config(settings, decode_mode=decode_mode)
    payload = {
        "tool": "run_bakeoff",
        "mode": mode,
        "date": date,
        "host": host,
        "device": device,
        "config": config,
        "arms": arms,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _install_fake_without_mx150(monkeypatch, **bpb_overrides) -> None:
    bpb = {"window": 1.30, "hybrid": 1.10, "tmt0": 1.20}
    bpb.update(bpb_overrides)
    _install_fake(
        monkeypatch,
        {
            arm: _raw(arm, value, include_mx150=False)
            for arm, value in bpb.items()
        },
    )


def test_mx150_results_injected_before_decide_and_provenance_recorded(
    monkeypatch, tmp_path
):
    _install_fake_without_mx150(monkeypatch)
    mx_path = _write_mx150(tmp_path / "bakeoff_mx150.json")
    out = tmp_path / "bakeoff.json"
    artifact = bakeoff.run_bakeoff(
        _settings(mx150_results=mx_path, out=out, write=True)
    )
    loaded = json.loads(out.read_text(encoding="utf-8"))

    for arm in bakeoff.BAKEOFF_ARMS:
        entry = loaded["screening"]["arms"][arm]
        for name in bakeoff.MX150_FIELDS:
            assert entry[name]["status"] == "MEASURED"
            assert entry[name]["reason"] is None
        assert entry["inference_tok_s"]["value"] == pytest.approx(20.0)
        assert entry["inference_p99_ms"]["value"] == pytest.approx(100.0)
        assert entry["vram_mb"]["value"] == pytest.approx(1500.0)

    # an otherwise-ineligible (PENDING floor) best-bpb arm is now eligible
    assert loaded["decision"]["status"] == "DECIDED"
    assert loaded["decision"]["winner"] == "hybrid"
    assert loaded["decision"]["status"] == artifact["decision"]["status"]
    # the seed-2 rerun carries the same arm-level floor and confirms -> LOCKED
    assert loaded["seed2_rerun"]["arm"] == "hybrid"
    assert loaded["seed2_rerun"]["confirmation"]["status"] == "CONFIRMED"
    assert loaded["decision_status"] == "LOCKED"

    prov = loaded["mx150_results"]
    assert prov["path"] == str(mx_path.resolve())
    assert prov["sha256"] == hashlib.sha256(mx_path.read_bytes()).hexdigest()
    assert prov["host"] == "rima"
    assert prov["device"] == "mx150"
    assert prov["date"] == "2026-12-17T00:00:00Z"
    assert prov["arms_injected"] == list(bakeoff.BAKEOFF_ARMS)
    assert prov["arms_pending"] == []
    assert prov["seed2_rerun_injected"] == "hybrid"


def test_mx150_results_arm_absent_from_file_stays_pending(monkeypatch, tmp_path):
    _install_fake_without_mx150(monkeypatch)
    arms = {arm: _mx_record() for arm in ("window", "tmt0")}  # hybrid missing
    mx_path = _write_mx150(tmp_path / "mx.json", arms=arms)
    artifact = bakeoff.run_bakeoff(_settings(mx150_results=mx_path))

    screening = artifact["screening"]["arms"]
    for name in bakeoff.MX150_FIELDS:
        assert screening["hybrid"][name]["status"] == "PENDING"
        assert screening["hybrid"][name]["value"] is None
        assert "absent" in screening["hybrid"][name]["reason"]
    # a still-PENDING field keeps the exact rima command to measure it
    assert "--measure-inference" in screening["hybrid"]["inference_tok_s"]["command"]
    assert screening["window"]["inference_tok_s"]["status"] == "MEASURED"
    # the best-bpb arm cannot win on a PENDING floor: never silently pass
    assert "hybrid" not in artifact["decision"]["eligible"]
    assert "PENDING" in artifact["decision"]["rejected"]["hybrid"]["why_not_winner"]
    assert artifact["decision"]["winner"] == "tmt0"
    assert artifact["mx150_results"]["arms_pending"] == ["hybrid"]
    assert artifact["mx150_results"]["arms_injected"] == ["window", "tmt0"]
    assert artifact["mx150_results"]["seed2_rerun_injected"] == "tmt0"


def test_mx150_results_below_floor_gives_10_tok_s_ineligible(monkeypatch, tmp_path):
    _install_fake_without_mx150(monkeypatch)
    arms = {
        "window": _mx_record(tok_s=10.0),
        "hybrid": _mx_record(tok_s=20.0),
        "tmt0": _mx_record(tok_s=20.0),
    }
    mx_path = _write_mx150(tmp_path / "mx.json", arms=arms)
    artifact = bakeoff.run_bakeoff(_settings(mx150_results=mx_path))

    entry = artifact["screening"]["arms"]["window"]
    assert entry["inference_tok_s"]["value"] == pytest.approx(10.0)
    rejected = artifact["decision"]["rejected"]["window"]
    assert rejected["eligible"] is False
    assert "floor" in rejected["why_not_winner"]
    assert "10 tok/s" in rejected["why_not_winner"]
    assert artifact["decision"]["winner"] == "hybrid"


def test_mx150_results_above_p99_cap_gives_300_ms_ineligible(monkeypatch, tmp_path):
    _install_fake_without_mx150(monkeypatch)
    arms = {
        "window": _mx_record(),
        "hybrid": _mx_record(p99=300.0),
        "tmt0": _mx_record(),
    }
    mx_path = _write_mx150(tmp_path / "mx.json", arms=arms)
    artifact = bakeoff.run_bakeoff(_settings(mx150_results=mx_path))

    entry = artifact["screening"]["arms"]["hybrid"]
    assert entry["inference_p99_ms"]["value"] == pytest.approx(300.0)
    rejected = artifact["decision"]["rejected"]["hybrid"]
    assert rejected["eligible"] is False
    assert "p99" in rejected["why_not_winner"]
    # hybrid is capped out; tmt0 (1.20) has the best eligible bpb vs window (1.30)
    assert artifact["decision"]["winner"] == "tmt0"


@pytest.mark.parametrize("device", ["t4", "cpu"])
def test_mx150_results_file_from_non_mx150_device_is_rejected(tmp_path, device):
    path = _write_mx150(tmp_path / f"mx_{device}.json", device=device)
    with pytest.raises(ValueError, match="mx150"):
        bakeoff.load_mx150_results(path)


def test_run_bakeoff_rejects_t4_mx150_results_file(monkeypatch, tmp_path):
    def _no_training(*args, **kwargs):
        raise AssertionError("a rejected MX150 file must fail before training")

    monkeypatch.setattr(pretrain, "train_arm", _no_training)
    path = _write_mx150(tmp_path / "mx_t4.json", device="t4")
    with pytest.raises(ValueError, match="device"):
        bakeoff.run_bakeoff(_settings(mx150_results=path))


def test_mx150_results_unknown_arm_is_rejected(tmp_path):
    arms = {
        "window": _mx_record(),
        "fla_triton": _mx_record(),
    }
    path = _write_mx150(tmp_path / "mx.json", arms=arms)
    with pytest.raises(ValueError, match="unknown arm"):
        bakeoff.load_mx150_results(path)


def test_mx150_results_unusable_arm_stays_pending(monkeypatch, tmp_path):
    failed = _mx_record()
    failed.update({"status": "FAILED", "error": "RuntimeError: no cuda"})
    partial = _mx_record()
    partial["inference_tok_s"] = None
    arms = {"window": failed, "hybrid": partial, "tmt0": _mx_record()}
    path = _write_mx150(tmp_path / "mx.json", arms=arms)
    loaded = bakeoff.load_mx150_results(path)

    assert loaded["arms_usable"] == ["tmt0"]
    assert "FAILED" in loaded["arms_unusable"]["window"]
    assert "inference_tok_s is missing" in loaded["arms_unusable"]["hybrid"]
    assert loaded["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    # and through the merge: the unusable arms stay PENDING, never pass
    _install_fake_without_mx150(monkeypatch)
    artifact = bakeoff.run_bakeoff(_settings(mx150_results=path))
    screening = artifact["screening"]["arms"]
    assert screening["window"]["inference_tok_s"]["status"] == "PENDING"
    assert "unusable" in screening["window"]["inference_tok_s"]["reason"]
    assert screening["hybrid"]["inference_p99_ms"]["status"] == "PENDING"
    assert screening["tmt0"]["inference_tok_s"]["status"] == "MEASURED"
    assert artifact["decision"]["winner"] == "tmt0"
    assert artifact["mx150_results"]["arms_pending"] == ["window", "hybrid"]


def test_mx150_results_wrong_mode_is_rejected(tmp_path):
    path = _write_mx150(tmp_path / "mode.json", mode="bakeoff")
    with pytest.raises(ValueError, match="mode"):
        bakeoff.load_mx150_results(path)


def test_mx150_results_wrong_decode_mode_is_rejected(tmp_path):
    path = _write_mx150(tmp_path / "naive.json", decode_mode="naive_no_cache")
    with pytest.raises(ValueError, match="decode_mode"):
        bakeoff.load_mx150_results(path)


@pytest.mark.parametrize("status", ["FAILED", "PENDING", None])
def test_mx150_results_non_measured_status_is_unusable(tmp_path, status):
    record = _mx_record()
    record["status"] = status
    arms = {"window": record, "hybrid": _mx_record(), "tmt0": _mx_record()}
    path = _write_mx150(tmp_path / "status.json", arms=arms)

    loaded = bakeoff.load_mx150_results(path)
    assert loaded["arms_usable"] == ["hybrid", "tmt0"]
    assert "MEASURED" in loaded["arms_unusable"]["window"]


def test_mx150_results_fp16_precision_is_rejected(tmp_path):
    path = _write_mx150(tmp_path / "fp16.json", config=_mx150_config(precision="fp16-amp"))
    with pytest.raises(ValueError, match="precision"):
        bakeoff.load_mx150_results(path)


def test_mx150_results_shape_mismatch_is_rejected(tmp_path):
    path = _write_mx150(tmp_path / "shape.json", config=_mx150_config(d_model=512))
    with pytest.raises(ValueError, match="d_model"):
        bakeoff.load_mx150_results(path, bakeoff.QUICK)


def test_mx150_results_missing_protocol_field_is_rejected_as_stale(tmp_path):
    config = _mx150_config()
    config.pop("seq_len")
    path = _write_mx150(tmp_path / "stale.json", config=config)
    with pytest.raises(ValueError, match="seq_len"):
        bakeoff.load_mx150_results(path, bakeoff.QUICK)


def test_mx150_results_per_arm_head_mismatch_only_rejects_that_arm(tmp_path):
    config = _mx150_config()
    config["n_heads"] = {"window": 8, "hybrid": 8, "tmt0": 8}  # hybrid must be 10
    path = _write_mx150(tmp_path / "heads.json", config=config)

    loaded = bakeoff.load_mx150_results(path, bakeoff.QUICK)
    assert loaded["arms_usable"] == ["tmt0", "window"]
    assert "n_heads" in loaded["arms_unusable"]["hybrid"]
    assert "10" in loaded["arms_unusable"]["hybrid"]


def test_mx150_fallback_hybrid_requires_the_explicit_policy(tmp_path):
    path = _write_mx150(
        tmp_path / "fallback.json", config=_mx150_config(allow_fallback=True)
    )

    refused = bakeoff.load_mx150_results(path, bakeoff.QUICK)
    assert "hybrid" not in refused["arms_usable"]
    assert "--mx150-allow-fallback-hybrid" in refused["arms_unusable"]["hybrid"]
    assert refused["allow_fallback"] is True
    assert refused["fallback_hybrid_accepted"] is False

    accepted = bakeoff.load_mx150_results(
        path, bakeoff.QUICK, allow_fallback_hybrid=True
    )
    assert accepted["arms_usable"] == ["hybrid", "tmt0", "window"]
    assert accepted["allow_fallback_hybrid"] is True
    assert accepted["fallback_hybrid_accepted"] is True


def test_mx150_fallback_policy_is_recorded_in_the_main_artifact(monkeypatch, tmp_path):
    _install_fake_without_mx150(monkeypatch)
    path = _write_mx150(
        tmp_path / "fallback.json", config=_mx150_config(allow_fallback=True)
    )

    artifact = bakeoff.run_bakeoff(
        _settings(mx150_results=path, mx150_allow_fallback_hybrid=True)
    )
    assert artifact["provenance"]["mx150_allow_fallback_hybrid"] is True
    provenance = artifact["mx150_results"]
    assert provenance["allow_fallback_hybrid"] is True
    assert provenance["fallback_hybrid_accepted"] is True
    assert "hybrid" in provenance["arms_injected"]


def test_mx150_command_points_at_measure_inference_mode():
    command = bakeoff.mx150_command()
    assert "--measure-inference" in command
    # The command must produce an injectable artefact: stateful decode only.
    assert "--decode-mode stateful_cache" in command
    assert "results/bakeoff_mx150.json" in command
    assert "ssh" in command


# ---------------------------------------------------------------------------
# harness hardening: precision, strict FLA fallback, explicit sync
# ---------------------------------------------------------------------------
def _three_arms() -> dict:
    return {
        "window": _raw("window", 1.30),
        "hybrid": _raw("hybrid", 1.10),
        "tmt0": _raw("tmt0", 1.20),
    }


def test_settings_hardening_defaults_are_explicit():
    settings = bakeoff.BakeoffSettings()
    assert settings.precision == "fp32"
    assert settings.allow_fallback is False
    assert settings.allow_local_sync is False
    settings.validate()


def test_settings_validate_rejects_unknown_precision():
    with pytest.raises(ValueError, match="precision"):
        replace(bakeoff.QUICK, precision="bf16").validate()


def test_base_config_passes_precision_and_strict_fallback():
    cfg = bakeoff.base_config(bakeoff.QUICK)
    assert cfg.precision == "fp32"
    assert cfg.extras["allow_fallback"] is False

    opted_in = replace(bakeoff.QUICK, precision="fp16-amp", allow_fallback=True)
    cfg = bakeoff.base_config(opted_in)
    assert cfg.precision == "fp16-amp"
    assert cfg.extras["allow_fallback"] is True


# ---------------------------------------------------------------------------
# locked per-arm shape: hybrid 10 heads / head_dim 64, window+tmt0 8 / 80
# ---------------------------------------------------------------------------
def test_locked_per_arm_head_counts():
    settings = bakeoff.BakeoffSettings()
    assert bakeoff.arm_n_heads(settings, "hybrid") == 10
    assert bakeoff.arm_n_heads(settings, "window") == 8
    assert bakeoff.arm_n_heads(settings, "tmt0") == 8
    assert bakeoff.arm_head_dim(settings, "hybrid") == 64
    assert bakeoff.arm_head_dim(settings, "window") == 80
    assert bakeoff.arm_head_dim(settings, "tmt0") == 80
    # Locked d_model: 10 * 64 == 8 * 80 == 640.
    assert settings.d_model == 640
    assert 10 * 64 == 8 * 80 == settings.d_model


def test_base_config_carries_the_per_arm_head_count():
    settings = bakeoff.BakeoffSettings()
    assert bakeoff.base_config(settings, arm="hybrid").extras["n_heads"] == 10
    assert bakeoff.base_config(settings, arm="window").extras["n_heads"] == 8
    assert bakeoff.base_config(settings, arm="tmt0").extras["n_heads"] == 8
    # config_for_arm re-applies it to a base built for another arm
    base = bakeoff.base_config(settings, arm="window")
    assert bakeoff.config_for_arm(settings, base, "hybrid").extras["n_heads"] == 10
    assert bakeoff.config_for_arm(settings, base, "window").extras["n_heads"] == 8


def test_artifacts_record_the_per_arm_shape(monkeypatch):
    _install_fake(monkeypatch, _three_arms())
    artifact = bakeoff.run_bakeoff(_settings())
    shapes = artifact["provenance"]["arm_shapes"]
    assert shapes["hybrid"] == {"n_heads": 10, "head_dim": 64}
    assert shapes["window"] == {"n_heads": 8, "head_dim": 80}
    assert shapes["tmt0"] == {"n_heads": 8, "head_dim": 80}
    assert artifact["provenance"]["locked_contract"]["speed_tie_break_metric"] == (
        "train_tok_s"
    )

    measured = bakeoff.measure_inference(_tiny_settings())
    assert measured["config"]["n_heads"]["hybrid"] == 10
    assert measured["config"]["n_heads"]["window"] == 4
    assert measured["config"]["arm_shapes"]["hybrid"] == {
        "n_heads": 10,
        "head_dim": 4,
    }


def test_settings_validate_rejects_an_arm_shape_that_does_not_divide():
    # d_model 32 is divisible by 4 (window/tmt0) but not by the locked 10
    # heads of the hybrid arm.
    with pytest.raises(ValueError, match="hybrid arm's n_heads"):
        replace(bakeoff.QUICK, d_model=32, n_heads=4).validate()


def test_arm_model_builds_each_arm_at_its_locked_head_count():
    settings = _tiny_settings()
    base = bakeoff.base_config(settings)
    hybrid = pretrain.ArmModel(bakeoff.config_for_arm(settings, base, "hybrid"))
    assert {holder.block.n_heads for holder in hybrid.blocks} == {10}
    assert {holder.block.head_dim for holder in hybrid.blocks if holder.kind == "delta"} == {4}
    window = pretrain.ArmModel(bakeoff.config_for_arm(settings, base, "window"))
    assert {holder.block.n_heads for holder in window.blocks} == {4}
    tmt0 = pretrain.ArmModel(bakeoff.config_for_arm(settings, base, "tmt0"))
    assert {holder.block.n_heads for holder in tmt0.blocks} == {4}


def test_artifact_provenance_records_precision_and_fallback(monkeypatch):
    _install_fake(monkeypatch, _three_arms())
    artifact = bakeoff.run_bakeoff(_settings())
    provenance = artifact["provenance"]
    assert provenance["precision"] == "fp32"
    assert provenance["allow_fallback"] is False
    assert provenance["sync"] == {
        "requested": False,
        "allow_local_sync": False,
        "remote_kind": None,
        "hook_opened": False,
    }

    artifact = bakeoff.run_bakeoff(_settings(precision="fp16-amp", allow_fallback=True))
    provenance = artifact["provenance"]
    assert provenance["precision"] == "fp16-amp"
    assert provenance["allow_fallback"] is True


def test_cli_precision_and_fallback_flags_reach_settings(monkeypatch):
    _install_fake(monkeypatch, _three_arms())
    seen: dict = {}
    original = bakeoff.run_bakeoff

    def spy(settings):
        seen["settings"] = settings
        return original(settings)

    monkeypatch.setattr(bakeoff, "run_bakeoff", spy)
    assert bakeoff.main(["--quick", "--no-write"]) == 0
    assert seen["settings"].precision == "fp32"
    assert seen["settings"].allow_fallback is False
    assert seen["settings"].allow_local_sync is False

    assert (
        bakeoff.main(
            ["--quick", "--precision", "fp16-amp", "--allow-fla-fallback", "--no-write"]
        )
        == 0
    )
    assert seen["settings"].precision == "fp16-amp"
    assert seen["settings"].allow_fallback is True


def test_cli_mx150_policy_and_seed2_opt_in_reach_settings(monkeypatch, tmp_path):
    _install_fake_without_mx150(monkeypatch)
    path = _write_mx150(tmp_path / "mx.json")
    seen: dict = {}
    original = bakeoff.run_bakeoff

    def spy(settings):
        seen["settings"] = settings
        return original(settings)

    monkeypatch.setattr(bakeoff, "run_bakeoff", spy)
    assert (
        bakeoff.main(
            [
                "--quick",
                "--mx150-results",
                str(path),
                "--mx150-allow-fallback-hybrid",
                "--allow-seed2-fallback-tol",
                "--no-write",
            ]
        )
        == 0
    )
    assert seen["settings"].mx150_allow_fallback_hybrid is True
    assert seen["settings"].allow_seed2_fallback_tol is True


def test_cli_mx150_policy_flag_is_refused_in_measure_mode():
    with pytest.raises(SystemExit) as excinfo:
        bakeoff.main(["--measure-inference", "--mx150-allow-fallback-hybrid", "--no-write"])
    assert excinfo.value.code == 2


def test_measure_inference_rejects_fp16_amp_via_parser(capsys):
    with pytest.raises(SystemExit) as excinfo:
        bakeoff.main(["--measure-inference", "--precision", "fp16-amp", "--no-write"])
    assert excinfo.value.code == 2
    assert "FP32" in capsys.readouterr().err


def test_cli_measure_inference_accepts_explicit_fp32(monkeypatch):
    stub = {
        "tool": "run_bakeoff",
        "mode": "measure_inference",
        "device": "mx150",
        "arms": {
            arm: {
                "status": "MEASURED",
                "label": bakeoff.ARM_LABELS[arm],
                "inference_tok_s": 20.0,
                "inference_p99_ms": 100.0,
                "vram_mb": 1000.0,
            }
            for arm in bakeoff.BAKEOFF_ARMS
        },
    }
    seen: dict = {}

    def fake_measure(settings):
        seen["settings"] = settings
        return stub

    monkeypatch.setattr(bakeoff, "measure_inference", fake_measure)
    assert bakeoff.main(["--measure-inference", "--precision", "fp32", "--no-write"]) == 0
    assert seen["settings"].precision == "fp32"


def test_sync_with_local_remote_is_refused_before_training(monkeypatch, tmp_path):
    monkeypatch.delenv("TMT_HUB_REMOTE", raising=False)
    calls: list = []
    _install_fake(monkeypatch, _three_arms(), calls=calls)

    with pytest.raises(RuntimeError, match="TMT_HUB_REMOTE.*--allow-local-sync"):
        bakeoff.run_bakeoff(_settings(sync=True, run_dir=str(tmp_path / "run")))

    assert calls == []  # refused before the throughput probes or any training


def test_sync_with_local_remote_allowed_by_flag(monkeypatch, tmp_path):
    monkeypatch.delenv("TMT_HUB_REMOTE", raising=False)
    calls: list = []
    _install_fake(monkeypatch, _three_arms(), calls=calls)

    artifact = bakeoff.run_bakeoff(
        _settings(
            sync=True,
            allow_local_sync=True,
            run_dir=str(tmp_path / "run"),
        )
    )

    assert calls  # training still ran
    assert artifact["provenance"]["sync"] == {
        "requested": True,
        "allow_local_sync": True,
        "remote_kind": "local",
        "hook_opened": True,
    }


def test_sync_with_hf_remote_is_accepted(monkeypatch, tmp_path):
    monkeypatch.setenv("TMT_HUB_REMOTE", "hf")
    calls: list = []
    _install_fake(monkeypatch, _three_arms(), calls=calls)

    class FakeHook:
        drained = 0

        def drain_at_exit(self, budget_s=600.0):
            self.drained += 1
            return None

    hook = FakeHook()
    opened: dict = {}

    def fake_open(run_dir, **kwargs):
        opened["run_dir"] = run_dir
        return hook

    monkeypatch.setattr(sync_hook, "open_sync_hook", fake_open)
    artifact = bakeoff.run_bakeoff(_settings(sync=True, run_dir=str(tmp_path / "run")))

    assert opened["run_dir"] == str(tmp_path / "run")
    assert hook.drained == 1
    assert artifact["provenance"]["sync"]["remote_kind"] == "hf"
    assert artifact["provenance"]["sync"]["hook_opened"] is True


def test_cli_allow_local_sync_flag_reaches_settings(monkeypatch, tmp_path):
    monkeypatch.delenv("TMT_HUB_REMOTE", raising=False)
    _install_fake(monkeypatch, _three_arms())
    monkeypatch.setattr(
        bakeoff, "QUICK", replace(bakeoff.QUICK, run_dir=str(tmp_path / "run"))
    )
    seen: dict = {}
    original = bakeoff.run_bakeoff

    def spy(settings):
        seen["settings"] = settings
        return original(settings)

    monkeypatch.setattr(bakeoff, "run_bakeoff", spy)
    assert bakeoff.main(["--quick", "--sync", "--allow-local-sync", "--no-write"]) == 0
    assert seen["settings"].sync is True
    assert seen["settings"].allow_local_sync is True


# ---------------------------------------------------------------------------
# --decode-mode: naive no-cache vs stateful KV cache (W-C17)
# ---------------------------------------------------------------------------
def test_decode_mode_choices_and_default():
    assert bakeoff.DECODE_MODES == ("naive_no_cache", "stateful_cache")
    assert bakeoff.BakeoffSettings().decode_mode == "naive_no_cache"
    bakeoff.QUICK.validate()
    replace(bakeoff.QUICK, decode_mode="stateful_cache").validate()


def test_settings_validate_rejects_unknown_decode_mode():
    with pytest.raises(ValueError, match="decode_mode"):
        replace(bakeoff.QUICK, decode_mode="cached").validate()


def test_measure_inference_stateful_cache_records_prefill_split():
    artifact = bakeoff.measure_inference(_tiny_settings(decode_mode="stateful_cache"))

    assert artifact["config"]["decode_mode"] == "stateful_cache"
    assert artifact["config"]["decode_modes_available"] == list(bakeoff.DECODE_MODES)
    assert "stateful_cache" in artifact["note"]
    assert "prefill" in artifact["note"]

    for arm in bakeoff.BAKEOFF_ARMS:
        record = artifact["arms"][arm]
        assert record["status"] == "MEASURED", record
        assert record["decode_mode"] == "stateful_cache"
        assert record["generated_tokens"] == 3
        assert math.isfinite(record["inference_tok_s"]) and record["inference_tok_s"] > 0
        assert math.isfinite(record["inference_p99_ms"]) and record["inference_p99_ms"] > 0
        # prefill is timed separately and excluded from the decode wall
        assert math.isfinite(record["prefill_s"]) and record["prefill_s"] > 0
        assert math.isfinite(record["prefill_ms_mean"]) and record["prefill_ms_mean"] > 0
        assert math.isfinite(record["prefill_tok_s"]) and record["prefill_tok_s"] > 0
        assert record["decode_s"] == pytest.approx(record["wall_s"])
        assert record["total_wall_s"] >= record["prefill_s"]
        assert record["vram_mb"] is None and record["vram_mb_reason"]


def test_measure_inference_naive_cache_has_no_prefill_phase():
    artifact = bakeoff.measure_inference(_tiny_settings())
    assert artifact["config"]["decode_mode"] == "naive_no_cache"
    for arm in bakeoff.BAKEOFF_ARMS:
        record = artifact["arms"][arm]
        assert record["decode_mode"] == "naive_no_cache"
        assert record["prefill_s"] is None
        assert record["prefill_ms_mean"] is None
        assert record["prefill_tok_s"] is None
        assert record["prefill_sane"] is None
        assert record["decode_s"] == pytest.approx(record["wall_s"])


def test_stateful_prefill_is_logged_separately_and_sanity_checked():
    artifact = bakeoff.measure_inference(_tiny_settings(decode_mode="stateful_cache"))
    # The contract is documented where the numbers are produced ...
    assert "excluded from that wall and from inference_p99_ms" in artifact["note"]
    assert "so the p99 is the maximum sample" in artifact["note"]
    for arm in bakeoff.BAKEOFF_ARMS:
        record = artifact["arms"][arm]
        # ... and enforced: prefill is finite/positive, kept out of tok/s.
        assert record["prefill_sane"] is True
        assert record["prefill_sanity_reason"] is None
        assert math.isfinite(record["prefill_s"]) and record["prefill_s"] > 0
        assert record["decode_s"] == pytest.approx(record["wall_s"])
        assert record["inference_tok_s"] == pytest.approx(
            record["generated_tokens"] / record["decode_s"]
        )
        assert record["expected_decode_samples"] == (
            record["gen_tokens"] * record["repeats"]
        )


def test_nearest_rank_p99_over_96_samples_is_the_max_sample():
    samples = list(range(1, 97))  # 32 generated tokens x 3 repeats = 96 samples
    assert len(samples) == 96
    assert math.ceil(0.99 * len(samples)) == len(samples)
    assert bakeoff._p99_nearest_rank(samples) == max(samples) == 96.0
    # ... and any shorter sample set still uses nearest rank, not interpolation.
    assert bakeoff._p99_nearest_rank([10.0, 20.0, 30.0]) == 30.0


@pytest.mark.parametrize("mode", ["naive_no_cache", "stateful_cache"])
def test_cli_decode_mode_flag_reaches_settings(monkeypatch, mode):
    stub = {
        "tool": "run_bakeoff",
        "mode": "measure_inference",
        "device": "mx150",
        "arms": {
            arm: {
                "status": "MEASURED",
                "label": bakeoff.ARM_LABELS[arm],
                "inference_tok_s": 20.0,
                "inference_p99_ms": 100.0,
                "vram_mb": 1000.0,
            }
            for arm in bakeoff.BAKEOFF_ARMS
        },
    }
    seen: dict = {}

    def fake_measure(settings):
        seen["settings"] = settings
        return stub

    monkeypatch.setattr(bakeoff, "measure_inference", fake_measure)
    assert bakeoff.main(["--measure-inference", "--decode-mode", mode, "--no-write"]) == 0
    assert seen["settings"].decode_mode == mode


def test_cli_rejects_unknown_decode_mode():
    with pytest.raises(SystemExit) as excinfo:
        bakeoff.main(["--measure-inference", "--decode-mode", "magic", "--no-write"])
    assert excinfo.value.code == 2


def test_run_bakeoff_provenance_records_decode_mode(monkeypatch):
    _install_fake(monkeypatch, _three_arms())
    assert (
        bakeoff.run_bakeoff(_settings())["provenance"]["decode_mode"]
        == "naive_no_cache"
    )
    assert (
        bakeoff.run_bakeoff(_settings(decode_mode="stateful_cache"))["provenance"][
            "decode_mode"
        ]
        == "stateful_cache"
    )


def test_stateful_mx150_results_inject_and_record_decode_mode(monkeypatch, tmp_path):
    _install_fake_without_mx150(monkeypatch)
    path = _write_mx150(tmp_path / "stateful.json")

    artifact = bakeoff.run_bakeoff(_settings(mx150_results=path))

    assert artifact["mx150_results"]["decode_mode"] == "stateful_cache"
    assert artifact["mx150_results"]["arms_injected"] == list(bakeoff.BAKEOFF_ARMS)
    assert artifact["decision_status"] == "LOCKED"


def test_naive_mx150_results_are_rejected(monkeypatch, tmp_path):
    _install_fake_without_mx150(monkeypatch)
    path = _write_mx150(tmp_path / "naive.json", decode_mode="naive_no_cache")

    with pytest.raises(ValueError, match="decode_mode"):
        bakeoff.run_bakeoff(_settings(mx150_results=path))


def test_mx150_results_without_decode_mode_is_rejected_as_stale(tmp_path):
    path = _write_mx150(tmp_path / "old.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("config")
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="config"):
        bakeoff.load_mx150_results(path)
