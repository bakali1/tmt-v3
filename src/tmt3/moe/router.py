"""Pooled-context document-level router for the Phase 4b Adapter-MoE.

The router maps ONE pooled vector per packed window/document (the mean of the
embedding output over the sequence) to ``K`` expert logits.  Routing is
top-1 softmax by default; top-2 is an ablation flag.  Everything here is
static-shape tensor algebra - no Python branching on routing values and no
data-dependent shapes - so the router body stays ``torch.compile`` friendly.

Modes
-----
``learned``  softmax over the K logits (inactive experts masked to ``-inf``),
             blended with the uniform distribution during a warmup window.
``oracle``   task-label routing: a label ``>= 0`` forces the one-hot expert,
             ``-1`` falls back to the learned (warmup-blended) distribution.
``proto``    an unlabeled centroid bank over frozen-base pooled hidden states:
             a document claims a free slot when its max cosine similarity is
             below ``sim_threshold``, otherwise it routes to the nearest slot
             and the bank is updated in place (``ema`` or ``frozen``).  The
             host-side assignment is injected as ``proto_idx``; the compiled
             forward only reads the resulting static index tensor.

Load balancing
--------------
Switch-style auxiliary loss ``L_aux = alpha * K * sum_i f_i * P_i`` where
``f_i`` is the hard top-1 assignment fraction (detached) and ``P_i`` is the
mean softmax probability.  Capacity is dropless by default (``capacity_factor
is None`` -> ``capacity = batch size``, nothing dropped).  An opt-in
``capacity_factor`` (legacy B2/B3 use 1.25) is enforced on the selected
assignments with a deterministic, stable-sort order (highest weight first,
ties keep the lower document index, then the lower slot); dropped assignments
keep their index but get weight 0, so the gather shape never changes.

Tie-breaking
------------
``topk_deterministic`` uses a stable descending sort and then canonicalises
the selected indices ascending: exact probability ties always resolve to the
lower expert index, independent of device sort instability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from tmt3.train import pretrain

#: Routing modes.
ROUTER_MODES = ("learned", "oracle", "proto")

#: Centroid-bank update rules for the ``proto`` router.
PROTO_UPDATE_RULES = ("ema", "frozen")


def _torch():
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError(
            "the Phase 4b router needs torch; install it or point TMT_TORCH_SITE "
            "at the offline CPU build"
        )
    return torch


@dataclass(frozen=True)
class RouterConfig:
    """One router's geometry and load-balancing policy."""

    n_experts: int = 4
    top_k: int = 1
    mode: str = "learned"
    warmup_steps: int = 0
    aux_alpha: float = 0.01
    capacity_factor: float | None = None
    # -- proto routing (ignored by learned/oracle) -----------------------
    proto_layer: int = 8
    sim_threshold: float = 0.8125
    ema_beta: float = 0.9
    centroid_update: str = "ema"
    probation_docs: int = 0
    probation_margin: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.n_experts, bool) or not isinstance(self.n_experts, int) or self.n_experts < 1:
            raise ValueError(f"n_experts must be a positive int, got {self.n_experts!r}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise ValueError(f"top_k must be an int, got {self.top_k!r}")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError(
                f"top_k must be in [1, n_experts={self.n_experts}], got {self.top_k}"
            )
        if self.mode not in ROUTER_MODES:
            raise ValueError(f"mode must be one of {ROUTER_MODES}, got {self.mode!r}")
        if int(self.warmup_steps) < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps!r}")
        if not (0.0 <= float(self.aux_alpha)):
            raise ValueError(f"aux_alpha must be >= 0, got {self.aux_alpha!r}")
        if self.capacity_factor is not None and not (float(self.capacity_factor) > 0):
            raise ValueError(
                f"capacity_factor must be > 0 or None, got {self.capacity_factor!r}"
            )
        if int(self.proto_layer) < 0:
            raise ValueError(f"proto_layer must be >= 0, got {self.proto_layer!r}")
        if not (0.0 <= float(self.sim_threshold) <= 1.0):
            raise ValueError(
                f"sim_threshold must be in [0, 1], got {self.sim_threshold!r}"
            )
        if not (0.0 < float(self.ema_beta) <= 1.0):
            raise ValueError(f"ema_beta must be in (0, 1], got {self.ema_beta!r}")
        if self.centroid_update not in PROTO_UPDATE_RULES:
            raise ValueError(
                f"centroid_update must be one of {PROTO_UPDATE_RULES}, "
                f"got {self.centroid_update!r}"
            )
        if int(self.probation_docs) < 0:
            raise ValueError("probation_docs must be >= 0")


@dataclass
class RouterOutput:
    """One routing decision for a batch of pooled documents."""

    probs: Any          # (B, K) routing probabilities (after warmup / labels)
    top_idx: Any        # (B, top_k) selected expert indices, ascending
    top_weights: Any    # (B, top_k) renormalised weights (capacity-masked)
    aux_loss: Any       # scalar tensor or None
    capacity: int | None
    dropped_fraction: Any  # scalar tensor
    warmup_lambda: Any  # scalar tensor in [0, 1]


def topk_deterministic(probs, k: int):
    """``(indices, weights)`` for the top-k of ``probs`` with stable tie-breaks.

    Indices are canonicalised ascending (so the expert set is independent of
    the probability order); weights are renormalised over the selected set.
    Pure tensor ops with static shapes.
    """
    torch = _torch()
    order = torch.argsort(probs, dim=-1, descending=True, stable=True)
    idx = order[..., : int(k)]
    idx, _ = torch.sort(idx, dim=-1)
    weights = probs.gather(-1, idx)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
        torch.finfo(weights.dtype).tiny
    )
    return idx, weights


def capacity_mask(probs, top_idx, top_weights, capacity_factor: float | None):
    """Deterministic capacity filter over the selected assignments.

    Returns ``(masked_weights, dropped_fraction, capacity)``.  With
    ``capacity_factor=None`` the arm is dropless: ``capacity = B`` (every
    document fits its expert) and ``dropped_fraction`` is exactly 0.  Otherwise
    ``capacity`` is ``ceil(capacity_factor * B / K)`` assignments per expert
    (at least 1).  Assignments are ranked by weight (stable: lower document
    index, then lower slot wins a tie); a dropped assignment keeps its expert
    index with weight 0 so every gather shape stays static.
    """
    torch = _torch()
    b, k = int(top_idx.shape[0]), int(top_idx.shape[1])
    n_experts = int(probs.shape[-1])
    if capacity_factor is None:
        return top_weights, torch.zeros((), dtype=top_weights.dtype, device=top_weights.device), b
    capacity = max(1, int(math.ceil(float(capacity_factor) * b / n_experts)))
    flat_idx = top_idx.reshape(-1)
    flat_w = top_weights.reshape(-1)
    order = torch.argsort(flat_w, descending=True, stable=True)
    sorted_idx = flat_idx[order]
    onehot = torch.nn.functional.one_hot(sorted_idx, n_experts).to(flat_w.dtype)
    counts = onehot.cumsum(dim=0)
    rank = counts.gather(1, sorted_idx[:, None]).squeeze(1) - 1
    keep_sorted = rank < capacity
    keep = torch.zeros_like(keep_sorted)
    keep[order] = keep_sorted
    masked = top_weights * keep.reshape(b, k).to(top_weights.dtype)
    dropped = 1.0 - keep_sorted.to(top_weights.dtype).mean()
    return masked, dropped, capacity


def switch_aux_loss(probs, top_idx, alpha: float):
    """Switch load-balance loss ``alpha * K * sum_i f_i * P_i`` (or None)."""
    torch = _torch()
    if not float(alpha):
        return None
    n_experts = int(probs.shape[-1])
    probs_mean = probs.mean(dim=0)                       # P_i, differentiable
    assigned = top_idx[:, 0]
    fraction = torch.nn.functional.one_hot(
        assigned, n_experts
    ).to(probs.dtype).mean(dim=0)                        # f_i, detached
    return float(alpha) * float(n_experts) * (fraction * probs_mean).sum()


class MoERouter(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """Pooled-context linear router with warmup, label routing and aux loss."""

    def __init__(self, d_model: int, config: RouterConfig | None = None) -> None:
        super().__init__()
        torch = _torch()
        self.config = config or RouterConfig()
        self.d_model = int(d_model)
        self.is_proto = self.config.mode == "proto"
        if self.is_proto:
            # The proto router has no linear projection: its "router" is the
            # unlabeled centroid bank below (buffers, never optimizer state).
            self.proj = None
            self.register_buffer(
                "proto_centroids", torch.zeros(self.config.n_experts, self.d_model)
            )
            self.register_buffer(
                "proto_counts", torch.zeros(self.config.n_experts, dtype=torch.long)
            )
            self.register_buffer(
                "proto_filled", torch.zeros(self.config.n_experts, dtype=torch.bool)
            )
            # Per-slot probation window (spawn: force docs near the seed).
            self.register_buffer(
                "proto_probation", torch.zeros(self.config.n_experts, dtype=torch.long)
            )
            self._proto_idx = None
        else:
            self.proj = torch.nn.Linear(self.d_model, self.config.n_experts, bias=True)
            self._proto_idx = None
        self.register_buffer(
            "active_mask",
            torch.ones(self.config.n_experts, dtype=torch.bool),
            persistent=False,
        )

    # -- parameter accounting ---------------------------------------------
    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def parameter_names(self) -> list[str]:
        return [name for name, _ in self.named_parameters()]

    # -- routing -----------------------------------------------------------
    def _warmup_lambda(self, step) -> Any:
        torch = _torch()
        warmup = int(self.config.warmup_steps)
        if warmup <= 0:
            return torch.ones((), dtype=torch.float32, device=self.active_mask.device)
        value = torch.as_tensor(step, dtype=torch.float32, device=self.active_mask.device)
        return (value / float(warmup)).clamp(0.0, 1.0)

    # -- proto centroid bank (host-side, in-place) -------------------------
    def _normalize(self, keys):
        torch = _torch()
        return torch.nn.functional.normalize(keys.float(), dim=-1)

    def _update_slot(self, slot: int, x, beta: float) -> None:
        torch = _torch()
        with torch.no_grad():
            if self.config.centroid_update == "ema":
                blended = (1.0 - beta) * self.proto_centroids[slot] + beta * x
                self.proto_centroids[slot].copy_(
                    torch.nn.functional.normalize(blended, dim=-1)
                )
            self.proto_counts[slot] += 1

    def proto_assign(self, keys, *, update: bool = True):
        """Host-side unlabeled assignment; updates the bank in place.

        Returns the ``(B, 1)`` expert index tensor and stores it as
        ``proto_idx`` for the next compiled forward.  Centroid writes use
        ``copy_``/indexed assignment so every buffer ``data_ptr`` is unchanged.
        """
        torch = _torch()
        with torch.no_grad():
            keys = self._normalize(keys.detach())
            thresh = float(self.config.sim_threshold)
            beta = float(self.config.ema_beta)
            margin = float(self.config.probation_margin)
            out: list[int] = []
            for b in range(int(keys.shape[0])):
                x = keys[b]
                sims = self.proto_centroids @ x
                avail = self.proto_filled & self.active_mask
                neg_inf = torch.finfo(sims.dtype).min
                # probation window: force docs close to a freshly seeded slot
                prob_sims = sims.masked_fill(~(avail & (self.proto_probation > 0)), neg_inf)
                if bool((self.proto_probation > 0).any()) and float(prob_sims.max()) >= margin:
                    slot = int(torch.argmax(prob_sims).item())
                    out.append(slot)
                    if update:
                        self._update_slot(slot, x, beta)
                        self.proto_probation[slot] = torch.clamp_min(
                            self.proto_probation[slot] - 1, 0
                        )
                    continue
                # Only *active* slots may be claimed: a spawn activates the
                # slot before seeding it, so B3_fixed never claims a slot the
                # spawner has not opened.
                free = (self.active_mask & ~self.proto_filled).nonzero()
                best = sims.masked_fill(~avail, neg_inf)
                if int(free.numel()) and (
                    not bool(avail.any()) or float(best.max()) < thresh
                ):
                    slot = int(free[0].item())
                    out.append(slot)
                    if update:
                        self.proto_centroids[slot].copy_(x)
                        self.proto_counts[slot] = 1
                        self.proto_filled[slot] = True
                    continue
                slot = int(torch.argmax(best).item())
                out.append(slot)
                if update:
                    self._update_slot(slot, x, beta)
        idx = torch.tensor(out, dtype=torch.long, device=keys.device).reshape(-1, 1)
        self._proto_idx = idx.detach()
        return idx

    def seed_centroid(self, slot: int, key) -> None:
        """Spawn hook: seed ``slot`` from a frozen-base key and open probation."""
        torch = _torch()
        with torch.no_grad():
            x = self._normalize(key.reshape(1, -1))[0]
            self.proto_centroids[int(slot)].copy_(x)
            self.proto_counts[int(slot)] = 1
            self.proto_filled[int(slot)] = True
            if int(self.config.probation_docs) > 0:
                self.proto_probation[int(slot)] = int(self.config.probation_docs)

    def reset_proto(self) -> None:
        torch = _torch()
        with torch.no_grad():
            self.proto_centroids.zero_()
            self.proto_counts.zero_()
            self.proto_filled.fill_(False)
            self.proto_probation.zero_()
        self._proto_idx = None

    def proto_report(self) -> dict[str, Any]:
        torch = _torch()
        occupied = self.proto_filled & self.active_mask
        return {
            "mode": "proto",
            "layer": int(self.config.proto_layer),
            "sim_threshold": float(self.config.sim_threshold),
            "centroid_update": str(self.config.centroid_update),
            "ema_beta": float(self.config.ema_beta),
            "probation_docs": int(self.config.probation_docs),
            "probation_margin": float(self.config.probation_margin),
            "active_slots": int(self.active_mask.sum().item()),
            "filled_slots": int(occupied.sum().item()),
            "counts": [int(v) for v in self.proto_counts.tolist()],
            "centroid_data_ptrs": [int(self.proto_centroids.data_ptr())],
        }

    def _route_proto(self, pooled) -> RouterOutput:
        torch = _torch()
        idx = self._proto_idx
        if idx is None or int(idx.shape[0]) != int(pooled.shape[0]):
            # Fallback for a bare forward (no host assignment yet): nearest
            # filled slot, never claims or updates.
            keys = self._normalize(pooled.detach())
            sims = keys @ self.proto_centroids.T
            sims = sims.masked_fill(
                ~(self.proto_filled & self.active_mask)[None, :],
                torch.finfo(sims.dtype).min,
            )
            idx = sims.argmax(dim=-1, keepdim=True)
        probs = torch.zeros(
            int(pooled.shape[0]),
            int(self.config.n_experts),
            dtype=torch.float32,
            device=pooled.device,
        )
        probs.scatter_(1, idx, 1.0)
        zeros = torch.zeros((), dtype=torch.float32, device=pooled.device)
        return RouterOutput(
            probs=probs,
            top_idx=idx,
            top_weights=torch.ones_like(probs[:, :1]),
            aux_loss=None,
            capacity=int(pooled.shape[0]),
            dropped_fraction=zeros,
            warmup_lambda=torch.ones((), dtype=torch.float32, device=pooled.device),
        )

    def route(self, pooled, *, labels=None, step=0) -> RouterOutput:
        """Route a batch of pooled document vectors.

        ``pooled`` is ``(B, d_model)``; ``labels`` is an optional ``(B,)`` long
        tensor where ``>= 0`` forces that expert (oracle / label-routed replay)
        and ``-1`` routes freely.
        """
        torch = _torch()
        if self.is_proto:
            return self._route_proto(pooled)

        logits = self.proj(pooled)
        mask = self.active_mask
        logits = logits.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(logits, dim=-1)

        lam = self._warmup_lambda(step)
        if int(self.config.warmup_steps) > 0:
            # Warmup: deterministic round-robin over the active experts (rotated
            # by the step) instead of a uniform distribution, whose top-1 would
            # tie-break every document onto expert 0.  The blend anneals to the
            # learned distribution as lam -> 1.
            batch = int(pooled.shape[0])
            positions = torch.arange(batch, device=probs.device)
            step_long = torch.as_tensor(step, device=probs.device).to(torch.long)
            expert_count = int(probs.shape[-1])
            rr = (positions + step_long) % expert_count
            rr = torch.where(mask[rr], rr, torch.zeros_like(rr))
            warm = torch.nn.functional.one_hot(rr, expert_count).to(probs.dtype)
            probs = (1.0 - lam) * warm + lam * probs

        if labels is not None:
            labels = labels.to(device=probs.device, dtype=torch.long)
            if int(labels.numel()) != int(probs.shape[0]):
                labels = None
        if labels is not None:
            valid = labels >= 0
            onehot = torch.nn.functional.one_hot(
                labels.clamp_min(0), int(probs.shape[-1])
            ).to(probs.dtype)
            probs = torch.where(valid[:, None], onehot, probs)

        top_idx, top_weights = topk_deterministic(probs, int(self.config.top_k))

        aux = (
            switch_aux_loss(probs, top_idx, float(self.config.aux_alpha))
            if self.config.mode == "learned"
            else None
        )

        top_weights, dropped, capacity = capacity_mask(
            probs,
            top_idx,
            top_weights,
            None if self.config.capacity_factor is None else float(self.config.capacity_factor),
        )
        return RouterOutput(
            probs=probs,
            top_idx=top_idx,
            top_weights=top_weights,
            aux_loss=aux,
            capacity=capacity,
            dropped_fraction=dropped,
            warmup_lambda=lam,
        )


__all__ = [
    "MoERouter",
    "PROTO_UPDATE_RULES",
    "ROUTER_MODES",
    "RouterConfig",
    "RouterOutput",
    "capacity_mask",
    "switch_aux_loss",
    "topk_deterministic",
]
