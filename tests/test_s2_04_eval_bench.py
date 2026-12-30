"""Regression tests for S2-04: #48, #50, #53, and bench_mixed_rank_dispatch try/finally."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from tmt3.eval.ce_ruler import (
    CESlice,
    INTERIOR_OVERLAP_BYTES,
    OVERLAP_ANCHOR_BYTES,
    OverlapError,
    _overlap_guard,
    _split_slices,
)
from tmt3.eval.cl_ruler import _se_per_byte, fact_split, make_fitted_cell

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_overlap_guard_detects_partial_overlap_with_train() -> None:
    anchor = OVERLAP_ANCHOR_BYTES
    shared = bytes(range(anchor))
    train = b"T" * 16 + shared
    held_out = CESlice(domain="d0", data=shared + b"H" * 16)
    with pytest.raises(OverlapError, match="partial byte overlap"):
        _overlap_guard([held_out], train)


def test_overlap_guard_allows_disjoint_train_and_held_out() -> None:
    train = b"A" * 64
    held_out = CESlice(domain="d0", data=b"B" * 64)
    _overlap_guard([held_out], train)


def test_overlap_guard_catches_interior_only_overlap_with_train() -> None:
    """A shared interior span (>= INTERIOR_OVERLAP_BYTES) with no boundary
    anchor match must still be caught (#48)."""
    shared = bytes((i * 13 + 7) % 251 for i in range(INTERIOR_OVERLAP_BYTES))
    train = b"T" * 500 + shared + b"U" * 500
    held_out = CESlice(domain="d0", data=b"H" * 500 + shared + b"I" * 500)
    with pytest.raises(OverlapError, match="partial byte overlap"):
        _overlap_guard([held_out], train)


def test_overlap_guard_allows_disjoint_large_bytes() -> None:
    """Large non-matching prefix/interior/suffix: no overlap, no error."""
    train = b"\x01" * 2000 + b"\x02" * 2000
    held_out = CESlice(domain="d0", data=b"\x03" * 2000 + b"\x04" * 2000)
    _overlap_guard([held_out], train)


def test_overlap_guard_allows_tiny_disjoint_bytes() -> None:
    _overlap_guard([CESlice(domain="d0", data=b"xyz")], b"abc")


def test_overlap_guard_catches_unaligned_exact_anchor_interior_overlap() -> None:
    """An exact INTERIOR_OVERLAP_BYTES shared span at unaligned offsets
    (37 in data, 91 in train) must be caught."""
    shared = bytes((i * 7 + 3) % 251 for i in range(INTERIOR_OVERLAP_BYTES))
    data = b"A" * 37 + shared + b"B" * 300
    train = b"C" * 91 + shared + b"D" * 300
    held_out = CESlice(domain="d0", data=data)
    with pytest.raises(OverlapError, match="partial byte overlap"):
        _overlap_guard([held_out], train)


def test_overlap_guard_allows_interior_boilerplate_below_threshold() -> None:
    """Short interior boilerplate (205-213 B) and INTERIOR_OVERLAP_BYTES - 1
    (511 B) must pass _overlap_guard without error."""
    for span_len in (205, 213, INTERIOR_OVERLAP_BYTES - 1):
        shared = bytes((i * 11 + 5) % 251 for i in range(span_len))
        train = b"T" * 400 + shared + b"U" * 400
        held_out = CESlice(domain="d0", data=b"H" * 400 + shared + b"I" * 400)
        _overlap_guard([held_out], train)


def test_overlap_guard_boundary_anchor_head_and_tail_still_fail() -> None:
    """Boundary overlap of >= OVERLAP_ANCHOR_BYTES (128 B) must fail closed
    for both head and tail anchors."""
    shared = bytes((i * 17 + 1) % 251 for i in range(OVERLAP_ANCHOR_BYTES))
    train = b"T" * 200 + shared + b"U" * 200
    with pytest.raises(OverlapError, match="partial byte overlap"):
        _overlap_guard([CESlice(domain="d0", data=shared + b"H" * 400)], train)
    with pytest.raises(OverlapError, match="partial byte overlap"):
        _overlap_guard([CESlice(domain="d0", data=b"H" * 400 + shared)], train)


def test_phase4a_overlap_guard_and_derived_metrics() -> None:
    """Immutable data/phase4a passes _overlap_guard for T1/T2/T3/fw_retain_eval
    and populates finite ACQUIRE/RETAIN for T1 and T2 via evaluate_ce_sets."""
    data_dir = REPO_ROOT / "data" / "phase4a"
    if not data_dir.is_dir():
        pytest.skip("data/phase4a missing on this host")

    from tmt3.cl.data import load_corpus
    from tmt3.cl.eval import compute_derived_metrics, evaluate_ce_sets

    corpus = load_corpus(data_dir)
    max_eval_bytes = 128_000
    for name, eval_bytes, train_bytes in (
        ("T1", corpus.tasks["T1"].eval_bytes[:max_eval_bytes], corpus.tasks["T1"].train_bytes),
        ("T2", corpus.tasks["T2"].eval_bytes[:max_eval_bytes], corpus.tasks["T2"].train_bytes),
        ("T3", corpus.tasks["T3"].eval_bytes[:max_eval_bytes], corpus.tasks["T3"].train_bytes),
        ("fw_retain_eval", corpus.fw_retain_bytes[:max_eval_bytes], corpus.fw_replay_bytes),
    ):
        slices = [
            CESlice(domain=name, data=s)
            for s in _split_slices(eval_bytes, 3, 20_000)
        ]
        _overlap_guard(slices, train_bytes)

    class _StubAdapter:
        def __init__(self, fill_value: float) -> None:
            self._lp = np.full(256, fill_value, dtype=np.float64)

        def logprobs(self, data: bytes) -> np.ndarray:
            return np.broadcast_to(self._lp, (len(data), 256)).copy()

    def _eval_stage(fill_value: float) -> dict[str, dict]:
        adapter = _StubAdapter(fill_value)
        out: dict[str, dict] = {}
        for name, eval_bytes, train_bytes in (
            ("T1_eval", corpus.tasks["T1"].eval_bytes, corpus.tasks["T1"].train_bytes),
            ("T2_eval", corpus.tasks["T2"].eval_bytes, corpus.tasks["T2"].train_bytes),
            ("T3_eval", corpus.tasks["T3"].eval_bytes, corpus.tasks["T3"].train_bytes),
            ("fw_retain_eval", corpus.fw_retain_bytes, corpus.fw_replay_bytes),
        ):
            res = evaluate_ce_sets(
                adapter,
                {name: eval_bytes},
                train_data=train_bytes,
                ngram_train=train_bytes[:1024],
                max_eval_bytes=max_eval_bytes,
            )
            out[name] = res
        return out

    points = {
        "T0": _eval_stage(-math.log(256)),
        "after_T1": _eval_stage(-math.log(200)),
        "after_T2": _eval_stage(-math.log(180)),
        "after_T3": _eval_stage(-math.log(160)),
    }
    derived = compute_derived_metrics(points)
    for task in ("T1", "T2"):
        acq = derived["ACQUIRE"][task]
        ret = derived["RETAIN"][task]
        assert acq is not None and math.isfinite(acq)
        assert ret is not None and math.isfinite(ret)


def test_make_fitted_cell_se_uses_test_row_count() -> None:
    rng = np.random.default_rng(0)
    board_size = 20
    # Deliberately asymmetric fact split: 8 fit rows, 24 test rows (total 32)
    fact_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7] + [10 + (i % 10) for i in range(24)])
    states = rng.normal(size=(len(fact_idx), 4))
    targets = rng.integers(0, 4, size=(len(fact_idx), 1))

    tr, te = fact_split(fact_idx, board_size)
    assert len(tr) == 8 and len(te) == 24

    cell = make_fitted_cell("fitted", states, targets, fact_idx, board_size, seed=0, alphabet_size=4)
    assert cell is not None
    p = cell["per_byte"]
    expected_se = math.sqrt(max(p * (1.0 - p), 0.0) / len(te))
    assert math.isclose(cell["se_per_byte"], expected_se, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        cell["se_per_byte"], _se_per_byte(p, len(targets), n_test=len(te)), rel_tol=1e-12, abs_tol=1e-12
    )


def test_tracer_no_store_prompt_matches_eval_tail() -> None:
    src = (REPO_ROOT / "src/tmt3/train/tracer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    tail_expr = None
    no_store_expr = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "tail" and isinstance(kw.value, ast.JoinedStr):
                    tail_expr = ast.unparse(kw.value)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "no_store":
                    if isinstance(node.value, ast.Call) and len(node.value.args) >= 3:
                        lam = node.value.args[2]
                        if isinstance(lam, ast.Lambda):
                            no_store_expr = ast.unparse(lam.body)
    assert tail_expr is not None
    assert no_store_expr is not None
    # Both must prepend fact_id before _query_prompt(fact_id)
    assert "fact_id" in tail_expr and "_query_prompt" in tail_expr
    assert "fact_id" in no_store_expr and "_query_prompt" in no_store_expr
    assert no_store_expr == tail_expr.replace("query.", "q.")


def test_bench_mixed_rank_dispatch_restores_in_finally() -> None:
    src = (REPO_ROOT / "tools/bench_mixed_rank_dispatch.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for stmt in node.finalbody:
                if "restore_unselected" in ast.unparse(stmt):
                    found = True
    assert found, "stack.restore_unselected(...) must be called in a finally block"
