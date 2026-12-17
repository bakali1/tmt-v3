"""CE ruler (frozen interface; filled in Wave 1).

Held-out nats/byte ±SE, >=3 slices x >=20k bytes, multi-domain. Always
reported beside the per-domain order-8 n-gram and the previous checkpoint
(unified plan §7.1 ruler 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CEResult:
    nats_per_byte: float
    se: float
    per_domain: dict[str, float] = field(default_factory=dict)
    ngram_baseline: dict[str, float] = field(default_factory=dict)


def evaluate_ce(model_or_ckpt: Any, slices: Any) -> CEResult:
    raise NotImplementedError
