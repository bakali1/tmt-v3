"""Parameter-role taxonomy + optimizer groups (frozen interface).

Reference: unified plan §3.5, §4.4 (F3). Every parameter is tagged
weight | decay | gate | memory | router; non-weight roles are weight-decay
exempt by default and get their own LR multiplier.

Tagging convention (the contract every block must satisfy, ADR-0011):

* A parameter may carry its role directly: ``param.param_role = "decay"``.
* Or its owning module may: ``module.param_role = "decay"`` - every parameter
  below that module inherits the role until a more specific tag overrides it.
* A block that is not an ``nn.Module`` declares roles through its frozen
  ``parameters()`` method by returning a mapping ``role -> iterable of
  params``; an iterable return is accepted only when the block itself carries
  ``param_role``.
* Anything else is an error: a block that forgets a role fails validation.
  Tied parameters (one Parameter reachable twice) are reported once.

:func:`build_optimizer` turns the role mapping into one AdamW with one param
group per role: ``weight`` gets the configured weight decay, every other role
gets ``weight_decay=0`` and its own LR multiplier.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Any

ROLES = ("weight", "decay", "gate", "memory", "router")

#: Roles that are weight-decay exempt by default (F3: wd on decay logits erodes
#: the memory timescales). ``weight`` is the only decayed role.
WD_EXEMPT_ROLES = tuple(role for role in ROLES if role != "weight")


def _load_torch():
    """Import torch, falling back to the offline CPU build at $TMT_TORCH_SITE."""
    try:
        import torch  # noqa: F401  (re-imported below for the return value)
        return torch
    except ModuleNotFoundError:
        site = os.environ.get("TMT_TORCH_SITE")
        if not site:
            return None
        if site not in sys.path:
            sys.path.append(site)
        try:
            import torch
            return torch
        except ModuleNotFoundError:
            return None


#: The torch module (or None). Tests may monkeypatch this to simulate absence.
torch = _load_torch()


def _check_role(role: Any, where: str) -> str:
    role = str(role)
    if role not in ROLES:
        raise ValueError(f"{where}: unknown parameter role {role!r}; expected one of {ROLES}")
    return role


def _declared_roles(obj: Any) -> Mapping[str, Any] | None:
    """Role mapping explicitly declared by ``obj``, or None.

    Understands an explicit ``param_roles()``/``role_map()`` method and the
    frozen block ``parameters()`` interface when it returns a mapping.
    """
    for attr in ("param_roles", "role_map"):
        declared = getattr(obj, attr, None)
        if callable(declared):
            result = declared()
            if isinstance(result, Mapping):
                return result
            raise TypeError(f"{type(obj).__name__}.{attr}() must return a role mapping")
    params = getattr(obj, "parameters", None)
    if callable(params) and not (torch is not None and isinstance(obj, torch.nn.Module)):
        result = params()
        if isinstance(result, Mapping):
            return result
    return None


def tag_parameters(module) -> dict[str, list]:
    """role -> list of parameters. Unregistered parameters are an error.

    ``module`` may be an ``nn.Module`` (its whole tree is walked), a plain
    block object with the frozen ``parameters()`` interface, or a list/tuple of
    either. Every role present in :data:`ROLES` is always a key of the result
    (an empty list when unused), so callers can index without guarding.
    """
    by_role: dict[str, list] = {role: [] for role in ROLES}
    seen: dict[int, str] = {}

    def add(role: Any, param: Any, where: str) -> None:
        role = _check_role(role, where)
        key = id(param)
        if key in seen:
            if seen[key] != role:
                raise ValueError(
                    f"{where}: parameter shared across roles "
                    f"{seen[key]!r} and {role!r}"
                )
            return
        seen[key] = role
        by_role[role].append(param)

    def collect(obj: Any, inherited: str | None, where: str) -> None:
        if isinstance(obj, (list, tuple)):
            for index, item in enumerate(obj):
                collect(item, inherited, f"{where}[{index}]")
            return
        if torch is not None and isinstance(obj, torch.nn.Module):
            local = getattr(obj, "param_role", inherited)
            for name, param in obj.named_parameters(recurse=False):
                role = getattr(param, "param_role", local)
                if role is None:
                    raise ValueError(
                        f"untagged parameter {where}.{name!r} of {type(obj).__name__}: "
                        f"set param_role to one of {ROLES}"
                    )
                add(role, param, f"{where}.{name}")
            for name, child in obj.named_children():
                collect(child, local, f"{where}.{name}")
            return
        declared = _declared_roles(obj)
        if declared is not None:
            for role, params in declared.items():
                for param in params:
                    add(role, param, f"{where}.{type(obj).__name__}")
            return
        params = getattr(obj, "parameters", None)
        if callable(params):
            role = getattr(obj, "param_role", inherited)
            if role is None:
                raise ValueError(
                    f"untagged parameters in {where}.{type(obj).__name__}: its "
                    f"parameters() returns no role mapping and no param_role is set"
                )
            for param in params():
                add(role, param, f"{where}.{type(obj).__name__}")
            return
        raise TypeError(
            f"{where}: cannot tag {type(obj).__name__} - not an nn.Module, a "
            "role-declaring block, or a list of either"
        )

    collect(module, None, "module")
    return by_role


def build_optimizer(params_by_role: dict[str, list], lr: float = 3e-4,
                    wd: float = 0.1, role_lr_mult: dict[str, float] | None = None):
    """One optimizer with per-role groups; wd applies to 'weight' only by default.

    Every non-empty role becomes its own AdamW param group, in :data:`ROLES`
    order: ``weight`` decays with ``wd``, all other roles are wd-exempt and use
    ``lr * role_lr_mult[role]`` (multiplier 1.0 when not given).
    """
    if torch is None:
        raise RuntimeError(
            "build_optimizer needs torch; install it or point TMT_TORCH_SITE at "
            "the offline CPU build"
        )
    if float(lr) <= 0:
        raise ValueError(f"lr must be positive, got {lr}")
    if float(wd) < 0:
        raise ValueError(f"weight decay must be non-negative, got {wd}")
    unknown = sorted(set(params_by_role) - set(ROLES))
    if unknown:
        raise ValueError(f"unknown parameter role(s) {unknown}; expected a subset of {ROLES}")
    multipliers = dict(role_lr_mult or {})
    unknown = sorted(set(multipliers) - set(ROLES))
    if unknown:
        raise ValueError(f"unknown lr multiplier role(s) {unknown}; expected {ROLES}")

    groups = []
    seen: set[int] = set()
    for role in ROLES:
        params = list(params_by_role.get(role, ()))
        if not params:
            continue
        for param in params:
            if id(param) in seen:
                raise ValueError(
                    f"parameter appears in more than one role group (role {role!r})"
                )
            seen.add(id(param))
        mult = float(multipliers.get(role, 1.0))
        if mult <= 0:
            raise ValueError(f"lr multiplier for role {role!r} must be positive, got {mult}")
        groups.append(
            {
                "role": role,
                "params": params,
                "lr": float(lr) * mult,
                "weight_decay": float(wd) if role == "weight" else 0.0,
            }
        )
    if not groups:
        raise ValueError("no parameters to optimize: params_by_role is empty")
    all_cuda = all(param.is_cuda for group in groups for param in group["params"])
    if all_cuda:
        try:
            return torch.optim.AdamW(groups, lr=float(lr), fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=float(lr))
