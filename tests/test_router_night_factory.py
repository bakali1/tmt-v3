"""Night-factory regression tests for src/tmt3/moe/router.py."""
from __future__ import annotations

import pytest

from tmt3.moe.router import RouterConfig


def test_router_config_validation():
    with pytest.raises(ValueError):
        RouterConfig(n_experts=True)
    with pytest.raises(ValueError):
        RouterConfig(n_experts=1.5)
    with pytest.raises(ValueError):
        RouterConfig(top_k=True)
