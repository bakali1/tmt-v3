"""Gate for the Phase 1a tracer sweep harness + verdict (W-A5, strengthened in
1a iteration 2).

CPU-only and fast: the full sweep is a tool run, not a test. This gate runs
the gate-sized ``--quick`` sweep once (shared fixture), exercises the verdict
logic both ways on synthetic rows - including the UNRESOLVED-CORE vs KILL
attribution (nothing answers -> never KILL) - and pins the shared wake+sleep
pipeline to a genuine ``tracer.run_trace`` call so the sharing cannot drift
from the tracer. The torch-dependent tests skip with a reason when torch is
absent; the torch-absent behaviour of the harness itself is a separate test.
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

import run_1a_tracer as harness  # noqa: E402
from tmt3.train import tracer  # noqa: E402

requires_torch = pytest.mark.skipif(
    tracer.torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


# ---------------------------------------------------------------------------
# synthetic rows for the pure verdict logic
# ---------------------------------------------------------------------------
def _summary(value: float) -> dict:
    return {
        "mean": value,
        "spread": 0.0,
        "min": value,
        "max": value,
        "n_seeds": 2,
        "per_seed": {"0": value, "1": value},
    }


def _row(arm, k, slot, *, retrieval, e2e, no_store, raw) -> dict:
    return {
        "arm": arm,
        "k": k,
        "slot_tokens": slot,
        "retrieval_recall": _summary(retrieval),
        "end_to_end_recall": _summary(e2e),
        "no_store_recall": _summary(no_store),
        "raw_lexical_recall": _summary(raw),
    }


def _grid(*, dense_e2e, dense_retrieval, bm25_e2e=0.0, bm25_retrieval=0.4,
          hybrid_e2e=0.0, hybrid_retrieval=0.5, no_store_e2e=0.1, raw=0.9,
          k=4, slot=64) -> list[dict]:
    """One complete (k, slot) cell: every arm plus the no-store control."""
    return [
        _row("dense", k, slot, retrieval=dense_retrieval, e2e=dense_e2e,
             no_store=no_store_e2e, raw=raw),
        _row("bm25", k, slot, retrieval=bm25_retrieval, e2e=bm25_e2e,
             no_store=no_store_e2e, raw=raw),
        _row("hybrid_rrf", k, slot, retrieval=hybrid_retrieval, e2e=hybrid_e2e,
             no_store=no_store_e2e, raw=raw),
        _row("no_store", k, slot, retrieval=0.0, e2e=no_store_e2e,
             no_store=no_store_e2e, raw=raw),
    ]


WINNING = _grid(dense_e2e=0.4, dense_retrieval=0.95)   # dense beats both controls
LOSING = _grid(dense_e2e=0.05, dense_retrieval=0.3)    # no arm beats both


# ---------------------------------------------------------------------------
# verdict logic, both ways
# ---------------------------------------------------------------------------
def test_verdict_continue_when_an_arm_beats_both_controls():
    decision = harness.decide_verdict(WINNING, "minilm:locked:v1")
    assert decision["verdict"] == "CONTINUE"
    assert decision["per_arm"]["dense"]["verdict"] == "CONTINUE"
    assert decision["cells"][0]["best_arm"] == "dense"
    assert decision["cells"][0]["best_arm_passes"] is True


def test_verdict_kill_when_no_arm_beats_both_controls():
    # dense answers something (0.05 > 0), so the tracer can answer: KILL is a
    # real verdict about the store/arms here, not a misattributed core failure.
    decision = harness.decide_verdict(LOSING, "minilm:locked:v1")
    assert decision["core_can_answer"] is True
    assert decision["verdict"] == "KILL"
    assert decision["per_arm"]["dense"]["verdict"] == "KILL"
    assert decision["per_arm"]["bm25"]["verdict"] == "KILL"
    assert decision["cells"][0]["passing_arms"] == []


def test_nothing_answers_is_unresolved_core_never_kill():
    # Retrieval is perfect but the core answers nothing: the kill criterion
    # would be measuring the core's copy ability, so it must not KILL.
    rows = _grid(dense_e2e=0.0, dense_retrieval=0.9, bm25_e2e=0.0, bm25_retrieval=1.0,
                 hybrid_e2e=0.0, hybrid_retrieval=1.0, no_store_e2e=0.0, raw=1.0)
    decision = harness.decide_verdict(rows, "minilm:locked:v1")
    assert decision["core_can_answer"] is False
    assert decision["verdict"] == "UNRESOLVED-CORE"
    assert decision["verdict"] != "KILL"
    assert decision["per_arm"]["bm25"]["verdict"] == "UNRESOLVED-CORE"
    assert decision["per_arm"]["no_store"]["verdict"] == "CONTROL"


def test_unresolved_core_keeps_stand_in_arms_pending_d2():
    rows = _grid(dense_e2e=0.0, dense_retrieval=0.9, bm25_e2e=0.0, bm25_retrieval=1.0,
                 hybrid_e2e=0.0, hybrid_retrieval=1.0, no_store_e2e=0.0, raw=1.0)
    decision = harness.decide_verdict(rows, "stand-in:hashing:v1")
    assert decision["verdict"] == "UNRESOLVED-CORE"
    assert decision["per_arm"]["dense"]["verdict"] == "PENDING-D2"
    assert decision["per_arm"]["hybrid_rrf"]["verdict"] == "PENDING-D2"
    assert decision["per_arm"]["bm25"]["verdict"] == "UNRESOLVED-CORE"


def test_arm_answers_but_fails_a_control_is_kill():
    # dense answers (0.2) but retrieval (0.5) loses to raw lexical (0.9).
    rows = _grid(dense_e2e=0.2, dense_retrieval=0.5, raw=0.9)
    decision = harness.decide_verdict(rows, "minilm:locked:v1")
    assert decision["core_can_answer"] is True
    assert decision["verdict"] == "KILL"
    assert decision["per_arm"]["dense"]["verdict"] == "KILL"


def test_verdict_kill_needs_both_controls():
    # Beats no-store but loses to raw lexical -> no pass.
    rows = _grid(dense_e2e=0.4, dense_retrieval=0.5, raw=0.9)
    decision = harness.decide_verdict(rows, "minilm:locked:v1")
    assert decision["verdict"] == "KILL"
    # Beats raw lexical but ties no-store -> no pass (strict against no-store).
    rows = _grid(dense_e2e=0.1, dense_retrieval=1.0, raw=0.9)
    decision = harness.decide_verdict(rows, "minilm:locked:v1")
    assert decision["verdict"] == "KILL"


def test_raw_lexical_control_ties_at_ceiling_do_not_fail():
    # raw lexical reaches 1.0 by construction on this stream; a tie is not a loss.
    row = _row("bm25", 4, 64, retrieval=1.0, e2e=0.2, no_store=0.1, raw=1.0)
    control = _row("no_store", 4, 64, retrieval=0.0, e2e=0.1, no_store=0.1, raw=1.0)
    beats_no_store, beats_raw, passes = harness.control_flags(row, control)
    assert (beats_no_store, beats_raw, passes) == (True, True, True)
    # ...while a strictly worse retrieval still fails.
    row = _row("dense", 4, 64, retrieval=0.97, e2e=0.2, no_store=0.1, raw=1.0)
    assert harness.control_flags(row, control)[2] is False


# ---------------------------------------------------------------------------
# PENDING-D2 logic
# ---------------------------------------------------------------------------
def test_pending_d2_only_for_dense_and_hybrid_with_stand_in():
    pending = harness.decide_verdict(WINNING, "stand-in:hashing:v1")
    assert pending["per_arm"]["dense"]["verdict"] == "PENDING-D2"
    assert pending["per_arm"]["hybrid_rrf"]["verdict"] == "PENDING-D2"
    # bm25 is embedder-independent: its verdict is final even under the stand-in.
    assert pending["per_arm"]["bm25"]["verdict"] in ("CONTINUE", "KILL")
    assert pending["per_arm"]["no_store"]["verdict"] == "CONTROL"
    # A win by a stand-in arm is never finalized as CONTINUE.
    assert pending["verdict"] == "PENDING-D2"

    locked = harness.decide_verdict(WINNING, "minilm:locked:v1")
    assert locked["per_arm"]["dense"]["verdict"] == "CONTINUE"
    assert locked["per_arm"]["hybrid_rrf"]["verdict"] in ("CONTINUE", "KILL")
    assert locked["verdict"] == "CONTINUE"


def test_bm25_win_is_final_under_stand_in():
    rows = _grid(dense_e2e=0.0, dense_retrieval=0.1, bm25_e2e=0.3, bm25_retrieval=0.95)
    decision = harness.decide_verdict(rows, "stand-in:hashing:v1")
    assert decision["per_arm"]["bm25"]["verdict"] == "CONTINUE"
    assert decision["verdict"] == "CONTINUE"


def test_quarantine_violation_forces_kill():
    decision = harness.decide_verdict(WINNING, "minilm:locked:v1", quarantine_ok=False)
    assert decision["verdict"] == "KILL"
    assert "quarantine" in decision["reason"]


# ---------------------------------------------------------------------------
# the quick sweep: complete grid, provenance, quarantine
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def quick_artifact():
    if tracer.torch is None:
        pytest.skip("torch not installed; set TMT_TORCH_SITE to the offline CPU build")
    return harness.run_sweep(harness.QUICK)


@requires_torch
def test_quick_run_produces_complete_grid(quick_artifact):
    cells = quick_artifact["cells"]
    seen = {(row["arm"], row["k"], row["slot_tokens"]) for row in cells}
    expected = {
        (arm, k, slot)
        for arm in harness.READ_ARMS
        for k in harness.KS
        for slot in harness.SLOT_TOKENS
    }
    assert seen == expected
    for row in cells:
        assert row["seeds"] == list(harness.QUICK.seeds)
        for metric in ("retrieval_recall", "end_to_end_recall",
                       "no_store_recall", "raw_lexical_recall"):
            summary = row[metric]
            assert set(summary) >= {"mean", "spread", "per_seed"}
            assert len(summary["per_seed"]) == len(harness.QUICK.seeds)
            assert 0.0 <= summary["mean"] <= 1.0


@requires_torch
def test_quick_run_marks_dense_and_hybrid_pending(quick_artifact):
    # QUICK runs the stand-in embedder: dense/hybrid must never be finalized.
    assert harness.HashingEmbedder.encoder_version_hash.startswith("stand-in:")
    assert quick_artifact["per_arm"]["dense"]["verdict"] == "PENDING-D2"
    assert quick_artifact["per_arm"]["hybrid_rrf"]["verdict"] == "PENDING-D2"


@requires_torch
def test_quick_run_verdict_is_attributed(quick_artifact):
    # Never KILL on a run where the core answered nothing, and never
    # UNRESOLVED-CORE when some retrieval arm did answer.
    if quick_artifact["core_can_answer"]:
        assert quick_artifact["verdict"] != "UNRESOLVED-CORE"
    else:
        assert quick_artifact["verdict"] == "UNRESOLVED-CORE"
    assert quick_artifact["verdict"] != "KILL" or quick_artifact["core_can_answer"]


@requires_torch
def test_quick_run_quarantines_probes(quick_artifact):
    assert quick_artifact["quarantine_ok"] is True
    assert quick_artifact["quarantine"]
    for key, counts in quick_artifact["quarantine"].items():
        assert counts["probe_facts"] > 0, f"stream {key} has no probes: vacuous audit"
        assert counts["probe_skipped_at_wake"] == counts["probe_facts"]
        assert counts["probe_fact_ids_in_store"] == 0
        assert counts["probe_payloads_in_store"] == 0
        assert counts["probe_slots_in_surprise"] == 0
        assert counts["t0_slots"] > 0
        assert counts["t0_slots_retrievable"] == 0
        assert counts["surprise_entries_non_t1"] == 0
        assert counts["clean"] is True


@requires_torch
def test_quick_run_autopsy_accounts_for_every_query(quick_artifact):
    autopsy = quick_artifact["autopsy"]
    assert autopsy is not None
    outcomes = harness.AUTOPSY_OUTCOMES
    for counts in autopsy["arms"].values():
        assert sum(counts[name] for name in outcomes) == autopsy["n_eval_queries"]


@requires_torch
def test_written_artifact_has_provenance_and_quarantine(quick_artifact, tmp_path):
    out = tmp_path / "results" / "1a_tracer.json"
    harness.write_artifact(quick_artifact, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    provenance = loaded["provenance"]
    for key in ("git_sha", "git_sha_available", "embedder", "seeds", "grid",
                "stream", "sizes", "environment", "timestamp_utc"):
        assert key in provenance
    assert provenance["embedder"] == harness.HashingEmbedder.encoder_version_hash
    assert provenance["embedder_is_stand_in"] is True
    assert provenance["seeds"] == list(harness.QUICK.seeds)
    assert provenance["sizes"]
    assert provenance["stream"]["n_steps"] == harness.QUICK.n_steps
    assert loaded["quarantine"]
    assert loaded["verdict"] == quick_artifact["verdict"]
    assert len(loaded["cells"]) == len(quick_artifact["cells"])
    assert loaded["kill_criterion"]["cells"]


# ---------------------------------------------------------------------------
# the shared pipeline must equal the committed run_trace
# ---------------------------------------------------------------------------
@requires_torch
def test_shared_pipeline_matches_run_trace(monkeypatch):
    # Wiring check, not a training-quality check: 2 copy epochs on both sides
    # keeps the sweep fast while the pipeline and run_trace must still agree.
    monkeypatch.setattr(tracer, "COPY_EPOCHS", 2)
    settings = replace(
        harness.QUICK,
        seeds=(0,),
        n_steps=24,
        ks=(4,),
        arms=("dense",),
        slot_tokens=(64,),
        autopsy=False,
    )
    artifact = harness.run_sweep(settings)
    row = artifact["cells"][0]
    reference = tracer.run_trace(
        harness.build_stream(settings, 0), arm="dense", k=4, slot_tokens=64, seed=0
    )
    assert row["retrieval_recall"]["per_seed"]["0"] == reference.retrieval_recall[4]
    assert row["end_to_end_recall"]["per_seed"]["0"] == reference.end_to_end_recall
    assert row["no_store_recall"]["per_seed"]["0"] == reference.no_store_recall
    assert row["raw_lexical_recall"]["per_seed"]["0"] == reference.raw_lexical_recall


# ---------------------------------------------------------------------------
# torch absent: reported PENDING with a reason, never a crash
# ---------------------------------------------------------------------------
def test_torch_absent_reports_pending(monkeypatch):
    monkeypatch.setattr(harness.tracer, "torch", None)
    artifact = harness.run_sweep(harness.QUICK)
    assert artifact["verdict"] == "PENDING"
    assert "torch" in artifact["pending_reason"]
    assert artifact["cells"] == []
    assert artifact["per_arm"]
    assert artifact["provenance"]["embedder"] == harness.HashingEmbedder.encoder_version_hash
