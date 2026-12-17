"""Config + run-card schema (frozen interface; filled in Phase 0 Wave 1).

Reference: TMT-UNIFIED-PLAN.md §8 Phase 0 deliverable 2, §11 decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Training modes of the system (unified plan §6).
PHASES = ("pretrain", "memory-wake", "consolidate", "RFT")

#: Optimizer parameter-role taxonomy (unified plan §4.4; F3).
PARAM_ROLES = ("weight", "decay", "gate", "memory", "router")


@dataclass(frozen=True)
class Config:
    """Validated run configuration. See configs/example.yaml for the full schema."""

    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunCard:
    """Pinned run-identity record (unified plan §8 Phase 0 deliverable 2)."""

    git_sha: str
    config_hash: str
    corpus_hash: str
    seed: int
    bpb: float | None = None
    bpb_se: float | None = None
    cl_scores: dict[str, float] = field(default_factory=dict)
    train_tok_s: float | None = None
    gen_tok_s_p50: float | None = None
    gen_tok_s_p99: float | None = None
    hardware: str = "cpu"

    def write(self, path: str | Path) -> None:
        raise NotImplementedError


def load_config(path: str | Path) -> Config:
    raise NotImplementedError
