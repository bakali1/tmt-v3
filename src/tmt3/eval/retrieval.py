"""Retrieval-recall ruler (frozen interface; filled in Wave 1).

recall@k of the gold slot on probe queries, k in {1,4,8}, per arm
(dense cosine / BM25 / hybrid RRF), reported separately from end-to-end
accuracy so a retrieval failure is never misread as a mechanism failure
(unified plan §7.1 ruler 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    #: arm name -> {k: recall@k}
    per_arm: dict[str, dict[int, float]] = field(default_factory=dict)


def recall_at_k(index: Any, queries: Any, k: int) -> RetrievalResult:
    raise NotImplementedError
