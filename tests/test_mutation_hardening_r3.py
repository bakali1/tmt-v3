"""Focused contracts for Round 3 AST mutation survivors."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tmt3.cl.lora import LoRAConfig, _block_shapes
from tmt3.eval.cl_ruler import FactStream, is_measured
from tmt3.eval.retrieval import Slot, _as_index


@pytest.mark.parametrize("rank", [True, 0, -1, 1.5, "2"])
def test_lora_config_rejects_invalid_rank_types_and_bounds(rank):
    with pytest.raises(ValueError, match="rank must be a positive int"):
        LoRAConfig(rank=rank)


def test_lora_config_accepts_minimum_rank_and_requires_positive_alpha():
    config = LoRAConfig(rank=1, alpha=0.25)
    assert config.scale == 0.25
    for alpha in (0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="alpha must be positive"):
            LoRAConfig(alpha=alpha)


def test_lora_block_shapes_preserve_inferred_dimensions():
    model = SimpleNamespace(
        frontend=SimpleNamespace(
            embedding=SimpleNamespace(weight=SimpleNamespace(shape=(8, 3)))
        ),
        mlps=[SimpleNamespace(
            gate=SimpleNamespace(weight=SimpleNamespace(shape=(5, 3)))
        )],
    )
    assert _block_shapes(model) == (3, 5)


@pytest.mark.parametrize("value", [None, float("nan"), "not numeric"])
def test_cl_ruler_marks_missing_or_invalid_values_unmeasured(value):
    assert is_measured(value) is False


@pytest.mark.parametrize("value", [0, -1.25, 2, "3.5"])
def test_cl_ruler_marks_finite_numeric_values_measured(value):
    assert is_measured(value) is True


@pytest.mark.parametrize("keys", [
    np.zeros((2, 3), dtype=np.uint8),
    np.zeros((2, 3, 5), dtype=np.uint8),
])
def test_fact_stream_requires_rank_three_four_byte_keys(keys):
    with pytest.raises(ValueError, match="keys must be"):
        FactStream(keys=keys, payloads=np.zeros_like(keys))


def test_retrieval_accepts_one_shot_iterable_of_slots():
    slots = (Slot(f"s{i}", np.eye(2)[i]) for i in range(2))
    index = _as_index(slots)
    assert index.ids == ["s0", "s1"]


def test_retrieval_rejects_non_slot_iterable():
    with pytest.raises(TypeError, match="sequence of Slot"):
        _as_index([Slot("ok", np.ones(2)), object()])
