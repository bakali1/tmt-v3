"""Opt-in I-21 (E49 embedding anchor) + I-16 (capped rare-byte CE) helpers.

Implements the surviving Phase 5 ``I-21 + I-16`` candidate described in
``docs/phase5_k8_v3_design.md`` and the S4-14 multi-seed study
(``origin/wip/swarm-s4-research:tools/toy_sims/rima_tmt3_s414_multiseed.py``).

Default behavior is strictly OFF: passing ``token_weights=None`` executes the
exact unweighted ``F.cross_entropy(..., reduction="none").mean()`` path with
zero overhead and bit-identical gradients.

Flagged ``#89`` / S4-14 specification nuances (not guessed silently):
- **Frozen-core I-21 nuance:** In S4-14, ``ANCHOR_LAMBDA = 2.0`` was applied to
  a *fully unfrozen* tiny model. In frozen-core ``cl_eval`` ``B2_PROTO``,
  ``frontend.embedding.weight`` has ``requires_grad=False``, so ``I-21``
  embedding MSE is intentionally a ``0.0``-grad no-op preserving exact E49 cone
  geometry while ``I-16`` upweighting acts on trainable upper LoRA adapters. On
  unfrozen embeddings, ``RareByteEmbeddingAnchor`` actively anchors the E49
  rows toward their initial float32 snapshot.
- **Empirical ``p`` vs synthetic ``spike``:** S4-14 used a known synthetic
  ``spike`` rate (``0.0026`` or ``0.0050``) in the capped inverse-frequency
  formula. Here ``p`` is measured directly from ``train_bytes`` (train-only,
  zero eval leakage; in ``cl_eval``, ``corpus.all_training_bytes()``) unless an
  explicit ``rare_weight`` override is supplied.
- **Shared E49 group weight & fixed floor:** S4-14 assigns a single shared
  ``inv_w`` to all bytes in ``E49_RARE_BYTES = (0x7B, 0x09, 0x0D)`` with a
  hardcoded floor ``min_weight=1.5`` and cap ``max_weight=4.0``. Distinct
  per-byte weights are not specified by S4-14 and are not invented here.
- **Weighted reduction normalization:** S4-14 called
  ``F.cross_entropy(..., weight=weights)`` (target-normalized mean). Here
  ``weighted_token_loss`` computes the equivalent normalized mean
  ``(per_tok * w).sum() / w.sum().clamp_min(1e-8)`` (in float32 for FP16/BF16
  inputs to avoid sum overflow) with ZERO ``.item()`` / Python-branch syncs so
  ``torch.compile`` keeps 0 graph breaks and 0 steady-state recompiles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

#: E49 collapsed-cluster bytes ('{', '\t', '\r'); matches tools/build_eval_v2plus.py.
E49_RARE_BYTES: tuple[int, ...] = (0x7B, 0x09, 0x0D)

VOCAB_SIZE = 256
DEFAULT_MAX_WEIGHT = 4.0
DEFAULT_MIN_WEIGHT = 1.5
EPS_P = 1e-4
EPS_W = 1e-8


def _is_finite_real(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _normalize_rare_bytes(rare_bytes: Sequence[int]) -> tuple[int, ...]:
    if not rare_bytes:
        raise ValueError("rare_bytes must be a nonempty sequence of byte values in 0..255")
    out: list[int] = []
    seen: set[int] = set()
    for b in rare_bytes:
        if isinstance(b, bool) or not isinstance(b, int) or not (0 <= b < VOCAB_SIZE):
            raise ValueError(f"rare_bytes entries must be ints in 0..255, got {b!r}")
        if b in seen:
            raise ValueError(f"duplicate byte 0x{b:02x} in rare_bytes")
        seen.add(b)
        out.append(b)
    return tuple(out)


@dataclass(frozen=True)
class RareByteConfig:
    """Configuration for opt-in I-16 rare-byte CE upweighting and I-21 anchor."""

    upweight: bool = False
    max_weight: float = DEFAULT_MAX_WEIGHT
    min_weight: float = DEFAULT_MIN_WEIGHT
    rare_weight: float | None = None
    anchor_lambda: float = 0.0
    rare_bytes: tuple[int, ...] = E49_RARE_BYTES

    def __post_init__(self) -> None:
        if not isinstance(self.upweight, bool):
            raise ValueError(f"upweight must be bool, got {self.upweight!r}")
        if not _is_finite_real(self.max_weight) or float(self.max_weight) < 1.0:
            raise ValueError(f"max_weight must be finite and >= 1.0, got {self.max_weight!r}")
        if (
            not _is_finite_real(self.min_weight)
            or float(self.min_weight) < 1.0
            or float(self.min_weight) > float(self.max_weight)
        ):
            raise ValueError(
                f"min_weight must be finite and in [1.0, max_weight={self.max_weight}], "
                f"got {self.min_weight!r}"
            )
        if self.rare_weight is not None:
            if (
                not _is_finite_real(self.rare_weight)
                or float(self.rare_weight) < 1.0
                or float(self.rare_weight) > float(self.max_weight)
            ):
                raise ValueError(
                    f"rare_weight must be finite and in [1.0, max_weight={self.max_weight}], "
                    f"got {self.rare_weight!r}"
                )
        if not _is_finite_real(self.anchor_lambda) or float(self.anchor_lambda) < 0.0:
            raise ValueError(
                f"anchor_lambda must be finite and >= 0.0, got {self.anchor_lambda!r}"
            )
        normalized = _normalize_rare_bytes(self.rare_bytes)
        object.__setattr__(self, "rare_bytes", normalized)
        object.__setattr__(self, "max_weight", float(self.max_weight))
        object.__setattr__(self, "min_weight", float(self.min_weight))
        if self.rare_weight is not None:
            object.__setattr__(self, "rare_weight", float(self.rare_weight))
        object.__setattr__(self, "anchor_lambda", float(self.anchor_lambda))

    @property
    def enabled(self) -> bool:
        return bool(self.upweight or self.anchor_lambda > 0.0)

    def to_prereg_dict(self) -> dict[str, object]:
        """Compact JSON-serializable preregistration snippet (call only when enabled)."""
        out: dict[str, object] = {
            "rare_bytes": [int(b) for b in self.rare_bytes],
        }
        if self.upweight:
            out["upweight"] = True
            out["max_weight"] = float(self.max_weight)
            out["min_weight"] = float(self.min_weight)
            if self.rare_weight is not None:
                out["rare_weight"] = float(self.rare_weight)
        if self.anchor_lambda > 0.0:
            out["anchor_lambda"] = float(self.anchor_lambda)
        return out


def compute_rare_byte_fraction(
    train_bytes: bytes | bytearray | memoryview | np.ndarray,
    rare_bytes: Sequence[int] = E49_RARE_BYTES,
) -> float:
    """Compute empirical fraction ``p`` of ``rare_bytes`` in ``train_bytes``."""
    rare_tuple = _normalize_rare_bytes(rare_bytes)
    if isinstance(train_bytes, np.ndarray):
        arr = np.asarray(train_bytes, dtype=np.uint8).reshape(-1)
    else:
        arr = np.frombuffer(train_bytes, dtype=np.uint8)
    if arr.size == 0:
        raise ValueError("train_bytes must be nonempty when computing rare-byte prevalence")
    counts = np.bincount(arr, minlength=VOCAB_SIZE)
    rare_count = int(sum(int(counts[b]) for b in rare_tuple))
    return float(rare_count) / float(arr.size)


def compute_capped_inverse_freq_weight(
    rare_fraction: float,
    *,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> float:
    """S4-14 capped inverse-frequency weight: ``clip(sqrt((1-p)/max(p, 1e-4)), min_w, max_w)``."""
    if not _is_finite_real(rare_fraction) or not (0.0 <= float(rare_fraction) <= 1.0):
        raise ValueError(f"rare_fraction must be in [0.0, 1.0], got {rare_fraction!r}")
    p = float(rare_fraction)
    raw = math.sqrt((1.0 - p) / max(p, EPS_P))
    return float(min(float(max_weight), max(float(min_weight), raw)))


def build_rare_byte_weight_table(
    cfg: RareByteConfig,
    *,
    device,
    train_bytes: bytes | bytearray | memoryview | np.ndarray | None = None,
):
    """Precompute a ``[256]`` ``torch.float32`` weight tensor once outside the training loop.

    Returns ``None`` when ``cfg.upweight`` is False so callers stay on the exact
    unweighted fast path. When ``cfg.upweight`` is True, fails closed with
    ``ValueError`` if neither ``train_bytes`` nor ``cfg.rare_weight`` is provided.
    """
    if not cfg.upweight:
        return None
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is required for build_rare_byte_weight_table")
    if cfg.rare_weight is not None:
        inv_w = float(cfg.rare_weight)
    else:
        if train_bytes is None:
            raise ValueError(
                "rare-byte upweighting requires train_bytes or explicit rare_weight"
            )
        p = compute_rare_byte_fraction(train_bytes, rare_bytes=cfg.rare_bytes)
        inv_w = compute_capped_inverse_freq_weight(
            p,
            min_weight=cfg.min_weight,
            max_weight=cfg.max_weight,
        )
    weights = torch.ones(VOCAB_SIZE, dtype=torch.float32, device=device)
    rare_idx = torch.tensor(cfg.rare_bytes, dtype=torch.long, device=device)
    weights.index_fill_(0, rare_idx, inv_w)
    return weights


def weighted_token_loss(logits, targets, token_weights=None):
    """Exact unweighted CE when ``token_weights is None``; else normalized weighted CE.

    When ``token_weights`` is provided, uses ``index_select`` and normalized
    reduction with ZERO ``.item()`` or tensor-value Python branches so
    ``torch.compile`` keeps 0 graph breaks and 0 steady-state recompiles. For
    FP16/BF16 per-token losses, computes the weighted sum/denominator in float32
    to prevent intermediate overflow.
    """
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    if token_weights is None:
        return F.cross_entropy(flat_logits, flat_targets, reduction="none").mean()
    per_tok = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    w = token_weights.index_select(
        0, flat_targets.clamp(0, token_weights.numel() - 1)
    )
    if per_tok.dtype in (torch.float16, torch.bfloat16):
        per_tok_f = per_tok.float()
        w_f = w.float()
        return ((per_tok_f * w_f).sum() / w_f.sum().clamp_min(EPS_W)).to(per_tok.dtype)
    w = w.to(dtype=per_tok.dtype)
    return (per_tok * w).sum() / w.sum().clamp_min(EPS_W)


class RareByteEmbeddingAnchor:
    """I-21 L2 trust-region anchor on the E49 embedding rows.

    Snapshots ``model.frontend.embedding.weight[e49_idx]`` in float32 once at
    construction. When ``anchor_lambda > 0`` and ``embedding.weight.requires_grad``
    is True, ``loss(model)`` returns ``anchor_lambda * F.mse_loss(cur, init)``.

    In frozen-core ``cl_eval`` ``B2_PROTO``, ``frontend.embedding.weight`` is
    frozen (``requires_grad=False``), so ``loss(model)`` returns ``None`` (a
    ``0.0``-grad no-op preserving exact cone geometry) while ``I-16``
    upweighting acts on the trainable upper LoRA adapters.
    """

    def __init__(
        self,
        model,
        *,
        anchor_lambda: float,
        rare_bytes: Sequence[int] = E49_RARE_BYTES,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is required for RareByteEmbeddingAnchor")
        if not _is_finite_real(anchor_lambda) or float(anchor_lambda) < 0.0:
            raise ValueError(f"anchor_lambda must be finite and >= 0.0, got {anchor_lambda!r}")
        self.anchor_lambda = float(anchor_lambda)
        self.rare_bytes = _normalize_rare_bytes(rare_bytes)
        emb = model.frontend.embedding.weight
        self.e49_idx = torch.tensor(self.rare_bytes, dtype=torch.long, device=emb.device)
        self.init_e49 = emb.index_select(0, self.e49_idx).detach().float().clone()
        self.embedding_requires_grad = bool(emb.requires_grad)

    def active(self, model) -> bool:
        emb = model.frontend.embedding.weight
        return self.anchor_lambda > 0.0 and bool(emb.requires_grad)

    def loss(self, model):
        """Return scalar anchor MSE loss tensor, or ``None`` if disabled or embedding is frozen."""
        if self.anchor_lambda <= 0.0:
            return None
        emb = model.frontend.embedding.weight
        if not emb.requires_grad:
            return None
        cur_e49 = emb.index_select(0, self.e49_idx).float()
        return self.anchor_lambda * F.mse_loss(cur_e49, self.init_e49)

    def status(self, model) -> dict[str, object]:
        emb_req = bool(model.frontend.embedding.weight.requires_grad)
        is_active = bool(self.anchor_lambda > 0.0 and emb_req)
        return {
            "enabled": bool(self.anchor_lambda > 0.0),
            "anchor_lambda": float(self.anchor_lambda),
            "rare_bytes": [int(b) for b in self.rare_bytes],
            "embedding_requires_grad": emb_req,
            "active": is_active,
            "frozen_core_noop": bool(self.anchor_lambda > 0.0 and not emb_req),
        }
