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


import os, sys, types
from pathlib import Path

def test_load_torch_fallback_sentinel(monkeypatch, tmp_path):
    stub = tmp_path / "torch.py"
    stub.write_text("SENTINEL = 42\n")
    monkeypatch.setenv("TMT_TORCH_SITE", str(tmp_path))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    # ensure site not already in path duplicate okay
    try:
        mod = D._load_torch()
        assert mod is not None
        assert getattr(mod, "SENTINEL", None) == 42
    finally:
        monkeypatch.delenv("TMT_TORCH_SITE", raising=False)
        monkeypatch.delitem(sys.modules, "torch", raising=False)
