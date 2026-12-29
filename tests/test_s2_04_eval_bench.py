"""Regression tests for S2-04: #48, #50, #53, and bench_mixed_rank_dispatch try/finally."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from tmt3.eval.ce_ruler import CESlice, OVERLAP_ANCHOR_BYTES, OverlapError, _overlap_guard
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
