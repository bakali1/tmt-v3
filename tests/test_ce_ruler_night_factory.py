"""Night-factory regression tests for src/tmt3/eval/ce_ruler.py.

Hypothesis: 2000 examples per property. Mutant run (20 AST mutations):
killed=2 survived=18 equivalent/invalid/timeout=0.
"""
from __future__ import annotations

import string

import pytest
from hypothesis import given, settings, strategies as st

from tmt3.eval.ce_ruler import _is_sha256_hex, _is_valid_nll, _is_valid_r, _is_exact_int, _safe_finite_float


@given(st.text(alphabet=string.hexdigits, min_size=0, max_size=70))
@settings(max_examples=2000)
def test_is_sha256_hex_length_and_case(s):
    if len(s) == 64 and all(c in "0123456789abcdef" for c in s):
        assert _is_sha256_hex(s) is True
    else:
        assert _is_sha256_hex(s) is False


@given(st.floats(allow_nan=True, allow_infinity=True))
@settings(max_examples=2000)
def test_nll_bounds(x):
    r = _is_valid_nll(x)
    if r is None:
        assert not (isinstance(x, (int, float)) and x == x and abs(x) != float("inf") and 0.0 <= x <= 700.0)
    else:
        assert 0.0 <= r <= 700.0


@given(st.floats(allow_nan=True, allow_infinity=True))
@settings(max_examples=2000)
def test_r_bounds(x):
    r = _is_valid_r(x)
    if r is None:
        pass
    else:
        assert 0.0 < r < 1.0


def test_is_sha256_hex_survivors():
    assert _is_sha256_hex("a" * 63) is False
    assert _is_sha256_hex("a" * 65) is False
    assert _is_sha256_hex("a" * 64) is True
    assert _is_sha256_hex(123) is False
    assert _is_sha256_hex(True) is False


def test_is_exact_int_survivors():
    assert _is_exact_int(True) is False
    assert _is_exact_int(False) is False
    assert _is_exact_int(5) is True
    assert _is_exact_int(5.0) is False


def test_safe_finite_float_survivors():
    from tmt3.eval.ce_ruler import _safe_finite_float

    assert _safe_finite_float(True) is None
    assert _safe_finite_float("x") is None
    assert _safe_finite_float(float("nan")) is None
    assert _safe_finite_float(1.5) == 1.5
