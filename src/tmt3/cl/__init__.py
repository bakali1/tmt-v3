"""Phase 4a continual-learning harness.

Arms A0-A4 fork from the immutable Phase 3 checkpoint
``phase3-window-final-step061035`` (never modified or retagged):

* A0 - frozen base, eval only
* A1 - full AdamW, new-domain stream only (plus the fixed 10% synth mix)
* A2 - full AdamW + 25% disjoint FineWeb replay
* A3 - rank-16 LoRA adapters (q,k,v,o,gate,up,down), frozen base, same replay
* A4 - frozen base + retrieval-index context, no gradient update
"""

from __future__ import annotations

__all__ = [
    "data",
    "eval",
    "lora",
    "retrieval",
    "train",
    "upload",
]
