"""Unit tests for 0-CU Phase 5 prototypes (tools/benchmark_causal_router.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "benchmark_causal_router.py"
ANATOMY_JSON = REPO_ROOT / "docs" / "diagnostics" / "adr0006_router_anatomy.json"


def _load_module():
    spec = importlib.util.spec_from_file_location("benchmark_causal_router", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bcr = _load_module()


# ---------------------------------------------------------------------------
# 1. Non-overlapping n >= 16 slice generator / validator (Issue #20)
# ---------------------------------------------------------------------------
def test_min_disjoint_bytes_matches_cl_eval_contract():
    # Default 3 x 20,000 B CE ruler requires 80,003 B (NOT 60,003 B).
    assert bcr.min_disjoint_bytes(3, 20_000) == 80_003
    # Phase 5 n=16 x 4,096 B requires 16 * 4,097 + 4,096 = 69,648 B.
    assert bcr.min_disjoint_bytes(16, 4_096) == 69_648


def test_generate_disjoint_slices_exact_boundary_passes():
    n, sb = 16, 128
    need = bcr.min_disjoint_bytes(n, sb)
    raw = bytes((i * 37 + (i // 256) * 13) % 256 for i in range(need))
    spans = bcr.generate_disjoint_slices(raw, domain="T1", n_slices=n, slice_bytes=sb)
    assert len(spans) == n
    report = bcr.validate_disjoint_slices(spans, slice_bytes=sb, min_slices=16)
    assert report == {
        "n_slices": 16,
        "n_domains": 1,
        "total_scored_bytes": 16 * sb,
        "all_disjoint": True,
    }
    # Confirm one byte less fails strictly.
    with pytest.raises(ValueError, match="need >= "):
        bcr.generate_disjoint_slices(raw[:-1], domain="T1", n_slices=n, slice_bytes=sb)


def test_generate_disjoint_slices_rejects_under_16():
    raw = bytes(range(256)) * 200
    with pytest.raises(ValueError, match="below required min_slices=16"):
        bcr.generate_disjoint_slices(raw, n_slices=3, slice_bytes=128)


def test_validate_disjoint_slices_catches_partial_overlap_and_train_leak():
    spans = [
        bcr.SliceSpan(
            domain="T1",
            start=i * 11,
            end=i * 11 + 11,
            data=bytes([i]) * 11,
        )
        for i in range(16)
    ]
    assert bcr.validate_disjoint_slices(spans, slice_bytes=10, min_slices=16)["all_disjoint"]

    # Partial overlap (1 byte) between slice 0 and slice 1 must fail.
    overlapping = list(spans)
    overlapping[1] = bcr.SliceSpan(domain="T1", start=10, end=21, data=b"X" * 11)
    with pytest.raises(ValueError, match="overlap by 1 bytes"):
        bcr.validate_disjoint_slices(overlapping, slice_bytes=10, min_slices=16)

    # Duplicate content across non-overlapping offsets must fail.
    dup = list(spans)
    dup[5] = bcr.SliceSpan(domain="T1", start=dup[5].start, end=dup[5].end, data=dup[0].data)
    with pytest.raises(ValueError, match="duplicate slice content"):
        bcr.validate_disjoint_slices(dup, slice_bytes=10, min_slices=16)

    # Train containment must fail.
    train_blob = b"prefix" + spans[3].data + b"suffix"
    with pytest.raises(ValueError, match="occurs in train_blob"):
        bcr.validate_disjoint_slices(spans, slice_bytes=10, min_slices=16, train_blob=train_blob)


# ---------------------------------------------------------------------------
# 2. Multi-prefix (64..1024) causal routing evaluation harness
# ---------------------------------------------------------------------------
def test_evaluate_causal_prefixes_multi_length():
    centroids = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    # First 128 tokens look like slot 3 (noisy prefix), later tokens converge to slot 0.
    noisy_t0 = [[0.0, 0.0, 0.0, 1.0]] * 128 + [[1.0, 0.0, 0.0, 0.0]] * 896
    probe = [[0.0, 0.0, 0.0, 1.0]] * 1024
    samples = [
        {"group": "T1", "label": 0, "token_vectors": noisy_t0},
        {"group": "probes", "label": None, "token_vectors": probe},
    ]
    res = bcr.evaluate_causal_prefixes(samples, centroids)
    assert tuple(res.keys()) == (64, 128, 256, 512, 1024)
    # Short prefix misroutes to slot 3; longer prefix recovers slot 0.
    assert res[64]["T1"]["accuracy"] == 0.0
    assert res[128]["T1"]["accuracy"] == 0.0
    assert res[512]["T1"]["accuracy"] == 1.0
    assert res[1024]["T1"]["accuracy"] == 1.0
    # Unlabeled probes remain routed to slot 3 with margin 1.0.
    assert res[1024]["probes"]["accuracy"] is None
    assert res[1024]["probes"]["slot_counts"] == [0, 0, 0, 1]
    assert res[1024]["probes"]["margin_mean"] == pytest.approx(1.0)


@pytest.mark.skipif(not ANATOMY_JSON.exists(), reason="router anatomy diagnostic JSON missing")
def test_summarize_router_anatomy_json_matches_mission_c():
    rows = bcr.summarize_router_anatomy_json(ANATOMY_JSON, arm="CL_frozen_s0")
    assert [r["prefix_len"] for r in rows] == [64, 128, 256, 512, 1024]
    p1024 = rows[-1]
    assert p1024["many:T1_eval"]["accuracy"] == pytest.approx(1.0)
    assert p1024["many:T2_eval"]["accuracy"] == pytest.approx(1.0)
    assert p1024["many:T3_eval"]["accuracy"] == pytest.approx(1.0)
    assert p1024["std:probes_eval"]["frac_s3"] == pytest.approx(1.0)
    assert p1024["std:probes_eval"]["margin_mean"] == pytest.approx(0.482, abs=0.002)
    assert p1024["std:probes_eval_shift"]["margin_mean"] == pytest.approx(0.520, abs=0.002)


# ---------------------------------------------------------------------------
# 3. Opt-in replay-slot exclusion freeze helper (Batch 1 s2 fix prototype)
# ---------------------------------------------------------------------------
def test_select_freeze_slot_excluding_replay_prevents_s2_slot1_freeze():
    # Models Batch 1 CL_frozen_s2 at end_T2: slot 0 already frozen after T1,
    # T2 sent 3,944 task docs into replay slot 1 vs 823 into slot 2, while
    # fw_replay and synth overwhelmingly target slot 1.
    routing_s2_t2 = {
        "task": [0, 3944, 823, 0],
        "fw_replay": [0, 1200, 10, 0],
        "synth": [0, 480, 0, 0],
    }
    decision = bcr.select_freeze_slot_excluding_replay(
        routing_s2_t2, already_frozen=(0,)
    )
    assert decision.selected_slot == 2
    assert 1 in decision.excluded_replay_slots
    assert decision.reason == "selected_max_task_excluding_replay"


def test_select_freeze_slot_excluding_replay_normal_s0_s1_unchanged():
    routing_t1 = {
        "task": [3000, 100, 0, 0],
        "fw_replay": [10, 1180, 0, 0],
        "synth": [0, 480, 0, 0],
    }
    d1 = bcr.select_freeze_slot_excluding_replay(routing_t1, already_frozen=())
    assert d1.selected_slot == 0
    assert d1.excluded_replay_slots == (1,)

    routing_t2 = {
        "task": [50, 200, 2400, 0],
        "fw_replay": [0, 1150, 40, 0],
        "synth": [0, 490, 0, 0],
    }
    d2 = bcr.select_freeze_slot_excluding_replay(routing_t2, already_frozen=(0,))
    assert d2.selected_slot == 2
    assert d2.excluded_replay_slots == (1,)


def test_select_freeze_slot_excluding_replay_safe_fallback_when_all_excluded():
    routing = {
        "task": [100, 3000, 0, 0],
        "fw_replay": [0, 1200, 0, 0],
        "synth": [0, 500, 0, 0],
    }
    decision = bcr.select_freeze_slot_excluding_replay(
        routing, already_frozen=(0,), min_task_docs=1
    )
    assert decision.selected_slot is None
    assert decision.reason == "no_eligible_non_replay_slot"


def test_cli_runs_against_real_anatomy_json(capsys):
    rc = bcr._cli(["--anatomy-json", str(ANATOMY_JSON), "--arm", "CL_frozen_s0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "arm=CL_frozen_s0" in out
    assert "1024 | 1.000 | 1.000 | 1.000" in out
