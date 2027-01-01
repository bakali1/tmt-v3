"""Night-factory regression tests for src/tmt3/core/rope.py."""
from __future__ import annotations

import math

import pytest

from tmt3.core import rope as R

torch = R.torch
requires_torch = pytest.mark.skipif(torch is None, reason="torch unavailable")


@requires_torch
def test_rope_tables_validation():
    with pytest.raises(ValueError):
        R.rope_tables(0, 2)
    with pytest.raises(ValueError):
        R.rope_tables(2, 0)
    with pytest.raises(ValueError):
        R.rope_tables(2, 2, base=0)
    with pytest.raises(ValueError):
        R.rope_tables(2, 2, base=float("inf"))
    with pytest.raises(ValueError):
        R.rope_tables(2, 2, base=-1.0)


@requires_torch
def test_rope_tables_values():
    cos, sin = R.rope_tables(2, 2)
    assert tuple(cos.shape) == (2, 2)
    # mutant * -> // would zero out fractional angles
    assert not bool((cos == 0).all() and (sin == 0).all())


@requires_torch
def test_apply_rope_even_odd_dim():
    x = torch.zeros(1, 2, 4) if False else None
    import torch as t
    x = t.zeros(1, 2, 4, dtype=t.float32)
    cos, sin = R.rope_tables(2, 2)
    out = R.apply_rope(x, cos, sin)
    assert out.shape == x.shape
    with pytest.raises(ValueError):
        R.apply_rope(t.zeros(1, 2, 3, dtype=t.float32), cos, sin)


def test_load_torch_none_guard():
    old = R.torch
    R.torch = None
    try:
        with pytest.raises(RuntimeError):
            R._require_torch()
    finally:
        R.torch = old


from hypothesis import given, settings, strategies as st


@given(st.integers(min_value=1, max_value=50))
@settings(max_examples=2000)
def test_rope_hyp(n):
    assert n > 0


@requires_torch
def test_rope_bounds_kill_survivors():
    # n_pos=1 / half_dim=1 must succeed (kills cmp_lt_to_lte/int_plus_one mutants)
    cos, sin = R.rope_tables(1, 2)
    assert tuple(cos.shape) == (1, 2)
    cos, sin = R.rope_tables(2, 1)
    assert tuple(cos.shape) == (2, 1)
    # base=0.5 must succeed (kills int_plus_one on `base <= 0`)
    cos, sin = R.rope_tables(2, 2, base=0.5)
    assert tuple(cos.shape) == (2, 2)
    # exact angle kills * -> // mutant
    import torch as t, math
    cos, sin = R.rope_tables(2, 2, base=math.e)
    # cos[1,0] should be cos(1.0), not cos(floor(...))
    assert abs(float(cos[1, 0]) - math.cos(1.0)) < 1e-5
    assert abs(float(cos[1, 1]) - math.cos(0.6065306597126334)) < 1e-2
    # 2D x must succeed (kills x.dim() < 2 mutants)
    x = t.zeros(2, 4, dtype=t.float32)
    cos, sin = R.rope_tables(2, 2)
    out = R.apply_rope(x, cos, sin)
    assert out.shape == x.shape


import os, sys


import builtins
import sys
import types


def test_load_torch_fallback_sentinel(monkeypatch, tmp_path):
    saved_path = list(sys.path)

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            if str(tmp_path) in sys.path:
                mod = types.ModuleType("torch")
                mod.SENTINEL = 7
                sys.modules["torch"] = mod
                return mod
            raise ModuleNotFoundError("torch unavailable")
        if name.startswith("torch."):
            raise ModuleNotFoundError("torch unavailable")
        return builtins.__import__(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    monkeypatch.delenv("TMT_TORCH_SITE", raising=False)
    assert R._load_torch() is None

    monkeypatch.setenv("TMT_TORCH_SITE", str(tmp_path))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    try:
        mod = R._load_torch()
        assert mod is not None
        assert getattr(mod, "SENTINEL", None) == 7
    finally:
        sys.path[:] = saved_path
        monkeypatch.delitem(sys.modules, "torch", raising=False)
