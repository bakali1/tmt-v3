"""Unit tests for S2-03b surgical fixes (#58, #60, #49, #51, #52, #56, #29)."""

from __future__ import annotations

import ast
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tmt3.config import ConfigError, _as_number
from tmt3.eval.cl_ruler import CLThresholds, no_regression_verdict
from tmt3.train.tracer import PackedContext, fit_context_to_window

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_store(slot_texts: dict[int, str]):
    class _Store:
        def get_record(self, slot_id: int):
            return SimpleNamespace(payload_raw_text=slot_texts[slot_id])

    return _Store()


# ---------------------------------------------------------------------------
# #49: no_regression_verdict rejects non-finite delta / se / thresholds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_no_regression_verdict_nonfinite_delta_is_unmeasured(bad: float) -> None:
    res = no_regression_verdict(bad, pilot_se=0.01)
    assert res["status"] == "UNMEASURED"
    assert res["flagged"] is False
    assert res["bound"] is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_no_regression_verdict_nonfinite_se_is_unmeasured(bad: float) -> None:
    res = no_regression_verdict(0.0, pilot_se=bad)
    assert res["status"] == "UNMEASURED"
    assert res["flagged"] is False
    assert res["bound"] is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_no_regression_verdict_nonfinite_threshold_is_unmeasured(bad: float) -> None:
    t = CLThresholds(max_delta_nats_per_byte=bad)
    res = no_regression_verdict(0.0, pilot_se=0.01, thresholds=t)
    assert res["status"] == "UNMEASURED"
    assert res["flagged"] is False
    assert res["bound"] is None


# ---------------------------------------------------------------------------
# #51: config._as_number rejects non-finite floats
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_config_as_number_rejects_nonfinite(bad: float) -> None:
    with pytest.raises(ConfigError):
        _as_number(bad, "test.field")


def test_config_as_number_accepts_finite() -> None:
    assert _as_number(3, "test.int") == 3.0
    assert _as_number(-1.5, "test.float") == -1.5


# ---------------------------------------------------------------------------
# #52: fit_context_to_window accounts for "\n" separator before tail
# ---------------------------------------------------------------------------
def test_fit_context_to_window_reserves_tail_separator() -> None:
    store = _make_store({0: "abc"})
    packed = PackedContext(text="abc", slots=[0])
    # Budget 4, tail "q" (1 B) -> room = 3 B.
    # Slot "abc" (3 B) + "\n" before tail (1 B) = 4 B > 3 B, so it must be dropped.
    context, kept, dropped = fit_context_to_window(store, packed, tail="q", max_len=4)
    assert context == "q"
    assert len(context.encode("utf-8")) <= 4
    assert kept == []
    assert dropped == [0]


def test_fit_context_to_window_keeps_when_separator_fits() -> None:
    store = _make_store({0: "abc"})
    packed = PackedContext(text="abc", slots=[0])
    context, kept, dropped = fit_context_to_window(store, packed, tail="q", max_len=5)
    assert context == "abc\nq"
    assert len(context.encode("utf-8")) == 5
    assert kept == [0]
    assert dropped == []


# ---------------------------------------------------------------------------
# #58 & #60: AST checks for try/finally guards around protect/restore & keep
# ---------------------------------------------------------------------------
def _calls_in_node(node: ast.AST, attr_name: str) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == attr_name
    ]


@pytest.mark.parametrize(
    "rel_path,expected_count",
    [
        ("tools/run_phase4b_moe.py", 1),
        ("tools/run_phase35_upcycle.py", 3),
    ],
)
def test_restore_unselected_always_in_finally(rel_path: str, expected_count: int) -> None:
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    in_finally = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for stmt in node.finalbody:
                in_finally += len(_calls_in_node(stmt, "restore_unselected"))
    total = len(_calls_in_node(tree, "restore_unselected"))
    assert total == expected_count
    assert in_finally == expected_count


def test_set_routed_keep_restored_in_finally() -> None:
    tree = ast.parse(
        (REPO_ROOT / "tools/run_phase35_upcycle.py").read_text(encoding="utf-8")
    )
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for stmt in node.finalbody:
                for call in _calls_in_node(stmt, "set_routed_keep"):
                    if (
                        call.args
                        and isinstance(call.args[0], ast.Constant)
                        and call.args[0].value == 1.0
                    ):
                        found = True
    assert found, "expected stack.set_routed_keep(1.0) inside a try/finally block"


# ---------------------------------------------------------------------------
# #56: check_secrets.sh uses POSIX lowercasing and passes on clean repo
# ---------------------------------------------------------------------------
def test_check_secrets_sh_no_bash4_lowercase() -> None:
    text = (REPO_ROOT / "tools/check_secrets.sh").read_text(encoding="utf-8")
    assert "${f,,}" not in text


def test_check_secrets_sh_runs_clean() -> None:
    proc = subprocess.run(
        ["bash", "tools/check_secrets.sh"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# #29: bounds checks on counts_for_steps and UpcycleStream.batch_for_step
# ---------------------------------------------------------------------------
def test_counts_for_steps_and_batch_for_step_bounds_in_source() -> None:
    cl_data_text = (REPO_ROOT / "src/tmt3/cl/data.py").read_text(encoding="utf-8")
    assert cl_data_text.count("raise IndexError(") >= 2
    assert "step range [{start}, {stop}) outside [0, {self.steps})" in cl_data_text
    assert "step range [{start}, {stop}) outside [0, {self.total_steps})" in cl_data_text

    upcycle_text = (REPO_ROOT / "tools/run_phase35_upcycle.py").read_text(
        encoding="utf-8"
    )
    assert "if not (0 <= step_idx < self.steps):" in upcycle_text
    assert "raise IndexError(" in upcycle_text
