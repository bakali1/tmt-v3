"""Deterministic CE ruler regressions."""
from tmt3.eval.ce_ruler import _is_exact_int, _is_sha256_hex, _safe_finite_float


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
    assert _safe_finite_float(True) is None
    assert _safe_finite_float("x") is None
    assert _safe_finite_float(float("nan")) is None
    assert _safe_finite_float(1.5) == 1.5
