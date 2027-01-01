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


import builtins
import sys
import types


def test_load_torch_fallback_sentinel(monkeypatch, tmp_path):
    stub = tmp_path / "torch.py"
    stub.write_text("SENTINEL = 42\n")

    saved_path = list(sys.path)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            if str(tmp_path) in sys.path:
                mod = types.ModuleType("torch")
                mod.SENTINEL = 42
                sys.modules["torch"] = mod
                return mod
            raise ModuleNotFoundError("torch unavailable")
        if name.startswith("torch."):
            raise ModuleNotFoundError("torch unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    # unset site -> None
    monkeypatch.delenv("TMT_TORCH_SITE", raising=False)
    assert D._load_torch() is None

    # set site -> stub sentinel
    monkeypatch.setenv("TMT_TORCH_SITE", str(tmp_path))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    try:
        mod = D._load_torch()
        assert mod is not None
        assert getattr(mod, "SENTINEL", None) == 42
    finally:
        sys.path[:] = saved_path
        monkeypatch.delitem(sys.modules, "torch", raising=False)
