"""Optional Hypothesis checks for the CE ruler."""
import string

import pytest

from tmt3.eval.ce_ruler import _is_sha256_hex, _is_valid_nll, _is_valid_r

pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402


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
