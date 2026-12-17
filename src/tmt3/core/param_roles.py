"""Parameter-role taxonomy + optimizer groups (frozen interface).

Reference: unified plan §3.5, §4.4 (F3). Every parameter is tagged
weight | decay | gate | memory | router; non-weight roles are weight-decay
exempt by default and get their own LR multiplier. Filled in Phase 2 Wave 1 (W-C4).
"""

from __future__ import annotations

ROLES = ("weight", "decay", "gate", "memory", "router")


def tag_parameters(module) -> dict[str, list]:
    """role -> list of parameters. Unregistered parameters are an error."""
    raise NotImplementedError


def build_optimizer(params_by_role: dict[str, list], lr: float = 3e-4,
                    wd: float = 0.1, role_lr_mult: dict[str, float] | None = None):
    """One optimizer with per-role groups; wd applies to 'weight' only by default."""
    raise NotImplementedError
