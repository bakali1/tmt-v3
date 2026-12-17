"""Order-8 byte n-gram baseline (frozen interface; filled in Wave 1).

Ported from fork tools/ngram_ce.py. Permanent baseline: beating it is a
floor, not a goal (finding F1).
"""

from __future__ import annotations


def order8_nll(data: bytes) -> float:
    raise NotImplementedError
