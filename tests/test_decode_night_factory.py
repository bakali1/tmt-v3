"""Night-factory regression tests for src/tmt3/core/decode.py."""
from __future__ import annotations

from hypothesis import given, settings, strategies as st

import tmt3.core.decode as D


def test_inference_mode_without_torch_returns_fn():
    old = D.torch
    D.torch = None
    try:
        def fn(x):
            return x + 1
        assert D._inference_mode(fn) is fn
    finally:
        D.torch = old


@given(st.integers())
@settings(max_examples=2000)
def test_decode_layer_kinds_constant(x):
    assert "window" in D.DECODE_LAYER_KINDS
    assert len(D.DECODE_LAYER_KINDS) == 3
