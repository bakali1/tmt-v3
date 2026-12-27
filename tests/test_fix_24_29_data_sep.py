"""Regression tests for Issue #24 and Issue #29 (src/tmt3/cl/data.py portion)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tmt3.cl import data as cl_data

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_separability_module():
    path = REPO_ROOT / "tools" / "check_phase35_separability.py"
    spec = importlib.util.spec_from_file_location("check_phase35_separability", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dummy_corpus() -> SimpleNamespace:
    blob = bytes(range(256)) * 2
    tasks = {
        name: SimpleNamespace(train_bytes=blob)
        for name in cl_data.TASK_NAMES
    }
    return SimpleNamespace(
        tasks=tasks,
        synth_train_stream=blob,
        fw_replay_bytes=blob,
    )


def _zero_counts() -> dict[str, int]:
    return {name: 0 for name in cl_data.SOURCE_ORDER}


# ---------------------------------------------------------------------------
# Issue #24: non-overlapping window sampling & disjoint split-half spans
# ---------------------------------------------------------------------------


def test_sample_windows_disjoint_and_sorted_spans():
    sep = _load_separability_module()
    seq_len = 8
    n_blocks = 20
    n_windows = 6
    # Encode block id in every byte of each block so overlap/repeats/order are exact.
    raw = b"".join(bytes([i]) * seq_len for i in range(n_blocks))

    windows = sep._sample_windows(raw, n_windows=n_windows, seq_len=seq_len, seed=123)
    assert windows.shape == (n_windows, seq_len)

    block_ids = [int(row[0]) for row in windows]
    for row, bid in zip(windows, block_ids):
        assert np.all(row == bid)

    # No duplicate or overlapping blocks.
    assert len(set(block_ids)) == n_windows
    # Sorted ascending so split-half train/test spans are strictly disjoint.
    assert block_ids == sorted(block_ids)
    split = n_windows // 2
    assert max(block_ids[:split]) < min(block_ids[split:])


def test_sample_windows_exact_minimum_size_succeeds():
    sep = _load_separability_module()
    seq_len = 4
    n_windows = 5
    raw = b"".join(bytes([i]) * seq_len for i in range(n_windows))

    windows = sep._sample_windows(raw, n_windows=n_windows, seq_len=seq_len, seed=0)
    assert windows.shape == (n_windows, seq_len)
    block_ids = [int(row[0]) for row in windows]
    assert block_ids == list(range(n_windows))


@pytest.mark.parametrize(
    "n_bytes,n_windows,seq_len",
    [
        (8, 2, 8),    # max_start == 0 previously repeated identical window
        (8, 4, 8),    # max_start == 0 with multiple windows
        (31, 4, 8),   # 1 byte short of 4 disjoint windows
        (7, 1, 8),    # smaller than single window
        (64, 0, 8),   # invalid n_windows
        (64, 2, 0),   # invalid seq_len
    ],
)
def test_sample_windows_rejects_short_or_invalid_inputs(n_bytes, n_windows, seq_len):
    sep = _load_separability_module()
    raw = bytes(range(256))[:n_bytes]
    with pytest.raises(ValueError):
        sep._sample_windows(raw, n_windows=n_windows, seq_len=seq_len, seed=42)


# ---------------------------------------------------------------------------
# Issue #29: StageStream & OrderFreeJointStream counts_for_steps bounds checks
# ---------------------------------------------------------------------------


def _make_streams(steps: int = 5):
    corpus = _dummy_corpus()
    stage = cl_data.StageStream(
        corpus,
        stage_index=1,
        steps=steps,
        batch_size=2,
        grad_accum=2,
        seq_len=16,
        seed=7,
        replay_ratio=0.25,
    )
    joint = cl_data.OrderFreeJointStream(
        corpus,
        steps_per_task=2,
        batch_size=2,
        grad_accum=2,
        seq_len=16,
        seed=7,
        replay_ratio=0.25,
    )
    return stage, joint


def test_stage_stream_counts_for_steps_valid_boundaries():
    stage, _ = _make_streams(steps=5)
    total = stage.steps

    assert stage.counts_for_steps(0, 0) == _zero_counts()
    assert stage.counts_for_steps(total, total) == _zero_counts()
    assert stage.counts_for_steps(0, total) == stage.counts_for_steps(0, None)
    assert sum(stage.counts_for_steps(0, total).values()) == stage.total_slots

    mid = 2
    left = stage.counts_for_steps(0, mid)
    right = stage.counts_for_steps(mid, None)
    full = stage.counts_for_steps(0, total)
    assert {k: left[k] + right[k] for k in cl_data.SOURCE_ORDER} == full


@pytest.mark.parametrize(
    "start,stop",
    [
        (-1, 2),
        (-1, None),
        (0, -1),
        (0, 6),
        (6, None),
        (6, 6),
        (3, 2),
    ],
)
def test_stage_stream_counts_for_steps_rejects_out_of_bounds(start, stop):
    stage, _ = _make_streams(steps=5)
    with pytest.raises(IndexError):
        stage.counts_for_steps(start, stop)


def test_order_free_joint_counts_for_steps_valid_boundaries():
    _, joint = _make_streams()
    total = joint.total_steps

    assert joint.counts_for_steps(0, 0) == _zero_counts()
    assert joint.counts_for_steps(total, total) == _zero_counts()
    assert joint.counts_for_steps(0, total) == joint.counts_for_steps(0, None)
    assert sum(joint.counts_for_steps(0, total).values()) == joint.total_slots

    mid = total // 2
    left = joint.counts_for_steps(0, mid)
    right = joint.counts_for_steps(mid, None)
    full = joint.counts_for_steps(0, total)
    assert {k: left[k] + right[k] for k in cl_data.SOURCE_ORDER} == full


@pytest.mark.parametrize(
    "start,stop",
    [
        (-1, 2),
        (-1, None),
        (0, -1),
        (0, 7),
        (7, None),
        (7, 7),
        (4, 3),
    ],
)
def test_order_free_joint_counts_for_steps_rejects_out_of_bounds(start, stop):
    _, joint = _make_streams()
    with pytest.raises(IndexError):
        joint.counts_for_steps(start, stop)
