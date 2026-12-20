"""Phase 4b Adapter-MoE: resident expert stack, router, spawn/sleep, packaging.

Modules
-------
``experts``  resident ``(K, ...)`` LoRA expert stack + slot hot-swap
``router``   pooled-context document-level top-k router, warmup, Switch aux loss
``spawn``    surprise-gated clone/spawn with lineage metadata (B3)
``sleep``    offline consolidation over the append-only episodic store (B3)
``package``  portable hash-verified adapter packages
``upload``   guarded adapter-only upload (never the base / latest / phase4a-*)
``serving``  merge one expert into a scratch base copy for serving
``arms``     B0-B3 definitions, parameter arithmetic, optimizers
"""

from __future__ import annotations

__all__ = [
    "arms",
    "experts",
    "package",
    "router",
    "serving",
    "sleep",
    "spawn",
    "upload",
]
