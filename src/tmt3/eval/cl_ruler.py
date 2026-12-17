"""CL ruler (frozen interface; filled in Wave 1).

Ported-and-trimmed from the fork's tools/cl_ruler.py. ACQUIRE (trained
head/adapter only), RETAIN through the model's own parameters reported
core-only / +store / +experts separately, NO-REGRESSION with the unified
inequality (unified plan §7.1 ruler 2, Phase 0 swarm W4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CLResult:
    acquire: float
    retain_core: float
    retain_store: float
    retain_experts: float
    no_regression: bool
    controls: dict[str, float] = field(default_factory=dict)


def evaluate_cl(model: Any, probes: Any) -> CLResult:
    raise NotImplementedError
