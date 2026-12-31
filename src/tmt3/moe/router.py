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
ROUTER_MODES = ("learned", "oracle", "proto", "cosine")

#: Centroid-bank update rules for the ``proto`` router.
PROTO_UPDATE_RULES = ("ema", "frozen", "running_mean")
#: EMA weight convention: legacy Phase 4b gives the new key weight ``beta``;
#: ``standard`` uses ``centroid <- beta * centroid + (1 - beta) * x``.
PROTO_EMA_MODES = ("new_weight", "standard")
#: Block-smoothed claim rule modes (``claim_block=1`` disables both).
PROTO_CLAIM_MODES = ("consecutive", "mean")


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
    ema_mode: str = "new_weight"
    probation_docs: int = 0
    probation_margin: float = 0.0
    claim_block: int = 1
    claim_block_mode: str = "consecutive"
    lock_after_updates: int = 0
    lock_at_stage_end: bool = False
    reserve_replay_slot: int | None = None
    replay_sources: tuple[str, ...] = ("fw_replay", "synth")
    # -- cosine-linear routing (Phase 3.5 upcycling; ignored by others) ----
    cosine_scale: float = 16.0
    aux_loss_free_balance: bool = False
    bias_update_rate: float = 0.01
    balance_bias_clip: float = 2.0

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
        if self.reserve_replay_slot is not None:
            rslot = int(self.reserve_replay_slot)
            if isinstance(self.reserve_replay_slot, bool) or not (0 <= rslot < self.n_experts):
                raise ValueError(
                    f"reserve_replay_slot must be in [0, {self.n_experts - 1}], "
                    f"got {self.reserve_replay_slot!r}"
                )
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
        if self.ema_mode not in PROTO_EMA_MODES:
            raise ValueError(
                f"ema_mode must be one of {PROTO_EMA_MODES}, got {self.ema_mode!r}"
            )
        if int(self.probation_docs) < 0:
            raise ValueError("probation_docs must be >= 0")
        if int(self.claim_block) < 1:
            raise ValueError(f"claim_block must be >= 1, got {self.claim_block!r}")
        if self.claim_block_mode not in PROTO_CLAIM_MODES:
            raise ValueError(
                f"claim_block_mode must be one of {PROTO_CLAIM_MODES}, "
                f"got {self.claim_block_mode!r}"
            )
        if int(self.lock_after_updates) < 0:
            raise ValueError(
                f"lock_after_updates must be >= 0, got {self.lock_after_updates!r}"
            )
        if not (math.isfinite(float(self.cosine_scale)) and float(self.cosine_scale) > 0.0):
            raise ValueError(
                f"cosine_scale must be positive and finite, got {self.cosine_scale!r}"
            )
        if not (float(self.bias_update_rate) >= 0.0):
            raise ValueError(
                f"bias_update_rate must be >= 0, got {self.bias_update_rate!r}"
            )
        if not (math.isfinite(float(self.balance_bias_clip)) and float(self.balance_bias_clip) > 0.0):
            raise ValueError(
                f"balance_bias_clip must be positive and finite, got {self.balance_bias_clip!r}"
            )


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
        self.is_cosine = self.config.mode == "cosine"
        if self.is_proto:
            # The proto router has no linear projection: its "router" is the
            # unlabeled centroid bank below (buffers, never optimizer state).
            self.proj = None
            self.cosine_weight = None
            self.register_buffer(
                "proto_centroids", torch.zeros(self.config.n_experts, self.d_model)
            )
            self.register_buffer(
                "proto_counts", torch.zeros(self.config.n_experts, dtype=torch.long)
            )
            self.register_buffer(
                "proto_filled", torch.zeros(self.config.n_experts, dtype=torch.bool)
            )
            # Slots frozen by lock-after-N / stage-end locking.
            self.register_buffer(
                "proto_locked", torch.zeros(self.config.n_experts, dtype=torch.bool)
            )
            # Per-slot probation window (spawn: force docs near the seed).
            self.register_buffer(
                "proto_probation", torch.zeros(self.config.n_experts, dtype=torch.long)
            )
            # Optional global centering mean (default zeros = exact no-op for legacy Phase 4b).
            self.register_buffer(
                "proto_mean", torch.zeros(self.d_model, dtype=torch.float32)
            )
            self._proto_idx = None
            self._proto_idx_pinned = False
            self._last_proto_slots: list[int] = []
            self.proto_claim_log: list[dict[str, Any]] = []
            self._proto_streak = 0
            self._proto_pending: list[Any] = []
            self._proto_recent: list[Any] = []
        elif self.is_cosine:
            # Cosine-Linear Router: unit-norm prototype vectors w_k with
            # learnable directions (param_role="router", wd-exempt per ADR-0011)
            # and non-grad aux-loss-free bias load balancing.
            self.proj = None
            w = torch.empty(self.config.n_experts, self.d_model, dtype=torch.float32)
            if self.config.n_experts <= self.d_model:
                # Orthonormal rows maximize initial angular separation.
                torch.nn.init.orthogonal_(w)
            else:
                torch.nn.init.normal_(w, mean=0.0, std=1.0)
            w = torch.nn.functional.normalize(w, dim=-1)
            self.cosine_weight = torch.nn.Parameter(w)
            self.cosine_weight.param_role = "router"
            self.register_buffer(
                "cosine_bias", torch.zeros(self.config.n_experts, dtype=torch.float32)
            )
            self._proto_idx = None
            self._proto_idx_pinned = False
            self._last_proto_slots: list[int] = []
        else:
            self.proj = torch.nn.Linear(self.d_model, self.config.n_experts, bias=True)
            self.proj.weight.param_role = "router"
            self.proj.bias.param_role = "router"
            self.cosine_weight = None
            self._proto_idx = None
            self._proto_idx_pinned = False
            self._last_proto_slots: list[int] = []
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
    def set_proto_mean(self, mean) -> None:
        """Set the global centering vector ``mu`` in place (``data_ptr`` stable)."""
        if not self.is_proto:
            raise ValueError("set_proto_mean() requires mode='proto'")
        torch = _torch()
        tensor = torch.as_tensor(
            mean, dtype=torch.float32, device=self.proto_mean.device
        )
        if tensor.ndim != 1 or int(tensor.shape[0]) != int(self.d_model):
            raise ValueError(
                f"proto_mean must have shape ({self.d_model},), got {tuple(tensor.shape)}"
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError("proto_mean must contain only finite values")
        ptr = int(self.proto_mean.data_ptr())
        with torch.no_grad():
            self.proto_mean.copy_(tensor)
        if int(self.proto_mean.data_ptr()) != ptr:
            raise RuntimeError("proto_mean in-place copy changed data_ptr")

    def _normalize(self, keys):
        torch = _torch()
        x = keys.float()
        if hasattr(self, "proto_mean") and self.proto_mean is not None:
            x = x - self.proto_mean.to(device=x.device, dtype=x.dtype)
        return torch.nn.functional.normalize(x, dim=-1)

    def _maybe_lock(self, slot: int) -> None:
        if (
            self.config.reserve_replay_slot is not None
            and int(slot) == int(self.config.reserve_replay_slot)
        ):
            return
        limit = int(self.config.lock_after_updates)
        if limit > 0 and not bool(self.proto_locked[slot].item()):
            if int(self.proto_counts[slot].item()) >= limit:
                self.proto_locked[slot] = True

    def _update_slot(self, slot: int, x, beta: float) -> None:
        torch = _torch()
        with torch.no_grad():
            if bool(self.proto_locked[slot].item()) or self.config.centroid_update == "frozen":
                self.proto_counts[slot] += 1
                return
            if self.config.centroid_update == "running_mean":
                count = max(1, int(self.proto_counts[slot].item()))
                blended = (float(count) * self.proto_centroids[slot] + x) / float(count + 1)
            elif self.config.ema_mode == "standard":
                blended = beta * self.proto_centroids[slot] + (1.0 - beta) * x
            else:  # legacy Phase 4b new-weight EMA
                blended = (1.0 - beta) * self.proto_centroids[slot] + beta * x
            self.proto_centroids[slot].copy_(
                torch.nn.functional.normalize(blended, dim=-1)
            )
            self.proto_counts[slot] += 1
            self._maybe_lock(slot)

    def _claim_slot(
        self,
        slot: int,
        seed,
        *,
        block_size: int = 1,
        stage: Any = None,
        step: Any = None,
        source: Any = None,
    ) -> None:
        torch = _torch()
        with torch.no_grad():
            self.proto_centroids[slot].copy_(seed)
            self.proto_counts[slot] = int(block_size)
            self.proto_filled[slot] = True
            self.proto_locked[slot] = False
        self.proto_claim_log.append(
            {
                "slot": int(slot),
                "stage": None if stage is None else str(stage),
                "step": None if step is None else int(step),
                "source": None if source is None else str(source),
                "block_size": int(block_size),
            }
        )
        self._maybe_lock(slot)

    def proto_assign(
        self,
        keys,
        *,
        update: bool = True,
        stage: Any = None,
        step: Any = None,
        source: Any = None,
    ):
        """Host-side unlabeled assignment; updates the bank in place.

        Returns the ``(B, 1)`` expert index tensor and stores it as
        ``proto_idx`` for the next compiled forward.  Centroid writes use
        ``copy_``/indexed assignment so every buffer ``data_ptr`` is unchanged.
        """
        torch = _torch()
        with torch.no_grad():
            orig_device = keys.device
            bsz = int(keys.shape[0])
            if bsz == 0:
                idx = torch.empty((0, 1), dtype=torch.long, device=orig_device)
                self._proto_idx = idx
                self._proto_idx_pinned = False
                self._last_proto_slots = []
                return idx

            keys = self._normalize(keys.detach())
            thresh = float(self.config.sim_threshold)
            beta = float(self.config.ema_beta)
            margin = float(self.config.probation_margin)
            block = max(1, int(self.config.claim_block))
            mode = str(self.config.claim_block_mode)

            if not update:
                # Read-only routing: transfer keys and tiny (K, D) bank
                # buffers to CPU once (zero GPU .item() syncs), compute
                # single-vector mv per doc (exact B=1 / pre-T1-C reduction
                # order), and compare probation threshold in Python float64.
                keys_cpu = keys.to("cpu")
                centroids_cpu = self.proto_centroids.detach().to("cpu")
                active_mask_cpu = self.active_mask.detach().to("cpu")
                filled_cpu = self.proto_filled.detach().to("cpu")
                probation_cpu = self.proto_probation.detach().to("cpu")
                neg_inf = torch.finfo(centroids_cpu.dtype).min
                avail = filled_cpu & active_mask_cpu
                has_avail = bool(avail.any().item())
                prob_pos = probation_cpu > 0
                has_prob = bool(prob_pos.any().item())
                prob_mask = avail & prob_pos
                free_mask = active_mask_cpu & ~filled_cpu
                free_idx = free_mask.nonzero()
                free = int(free_idx[0].item()) if int(free_idx.numel()) else None
                if not has_avail:
                    if free is not None:
                        fallback_slot = free
                    else:
                        alt = active_mask_cpu.nonzero()
                        if int(alt.numel()) == 0:
                            rslot = (
                                int(self.config.reserve_replay_slot)
                                if self.config.reserve_replay_slot is not None
                                else None
                            )
                            raise ValueError(
                                "no active task slot available "
                                f"(reserve_replay_slot={rslot}, update={update})"
                            )
                        fallback_slot = int(alt[0].item())
                out_eval: list[int] = []
                for b in range(bsz):
                    sims = centroids_cpu @ keys_cpu[b]
                    if has_prob:
                        prob_sims = sims.masked_fill(~prob_mask, neg_inf)
                        if float(prob_sims.max()) >= margin:
                            out_eval.append(int(torch.argmax(prob_sims).item()))
                            continue
                    if not has_avail:
                        out_eval.append(fallback_slot)
                        continue
                    best = sims.masked_fill(~avail, neg_inf)
                    out_eval.append(int(torch.argmax(best).item()))
                idx = torch.tensor(
                    out_eval, dtype=torch.long, device=orig_device
                ).reshape(-1, 1)
                self._proto_idx = idx.detach()
                self._proto_idx_pinned = False
                self._last_proto_slots = list(out_eval)
                return idx

            # Training path (update=True): move keys and tiny (K, D) bank
            # tensors to CPU once so the sequential claim/EMA loop performs
            # zero per-doc GPU .item() syncs, then copy_ modified buffers back
            # in place so every buffer data_ptr is preserved.
            keys_cpu = keys.to("cpu")
            centroids = self.proto_centroids.detach().to("cpu").clone()
            counts = self.proto_counts.detach().to("cpu").clone()
            filled = self.proto_filled.detach().to("cpu").clone()
            locked = self.proto_locked.detach().to("cpu").clone()
            probation = self.proto_probation.detach().to("cpu").clone()
            active_mask = self.active_mask.detach().to("cpu")
            centroids_dirty = False
            counts_dirty = False
            filled_dirty = False
            locked_dirty = False
            probation_dirty = False
            new_claims: list[dict[str, Any]] = []
            out: list[int] = []

            limit = int(self.config.lock_after_updates)
            centroid_update = self.config.centroid_update
            ema_mode = self.config.ema_mode
            rslot = (
                int(self.config.reserve_replay_slot)
                if self.config.reserve_replay_slot is not None
                else None
            )
            replay_src_set = {str(s) for s in self.config.replay_sources}
            task_mask = active_mask
            if rslot is not None:
                task_mask = active_mask.clone()
                task_mask[rslot] = False
            neg_inf = torch.finfo(centroids.dtype).min

            def doc_source(index: int) -> Any:
                if source is None:
                    return None
                if isinstance(source, (list, tuple)):
                    return str(source[index]) if index < len(source) else None
                return str(source)

            def maybe_lock_cpu(slot: int) -> None:
                nonlocal locked_dirty
                if rslot is not None and int(slot) == rslot:
                    return
                if limit > 0 and not bool(locked[slot].item()):
                    if int(counts[slot].item()) >= limit:
                        locked[slot] = True
                        locked_dirty = True

            def update_slot_cpu(slot: int, x_vec) -> None:
                nonlocal centroids_dirty, counts_dirty
                if bool(locked[slot].item()) or centroid_update == "frozen":
                    counts[slot] += 1
                    counts_dirty = True
                    return
                if centroid_update == "running_mean":
                    count = max(1, int(counts[slot].item()))
                    blended = (float(count) * centroids[slot] + x_vec) / float(
                        count + 1
                    )
                elif ema_mode == "standard":
                    blended = beta * centroids[slot] + (1.0 - beta) * x_vec
                else:  # legacy Phase 4b new-weight EMA
                    blended = (1.0 - beta) * centroids[slot] + beta * x_vec
                centroids[slot].copy_(
                    torch.nn.functional.normalize(blended, dim=-1)
                )
                centroids_dirty = True
                counts[slot] += 1
                counts_dirty = True
                maybe_lock_cpu(slot)

            def claim_slot_cpu(
                slot: int,
                seed_vec,
                *,
                block_size: int = 1,
                src_val: Any = None,
            ) -> None:
                nonlocal centroids_dirty, counts_dirty, filled_dirty, locked_dirty
                centroids[slot].copy_(seed_vec)
                counts[slot] = int(block_size)
                filled[slot] = True
                locked[slot] = False
                centroids_dirty = True
                counts_dirty = True
                filled_dirty = True
                locked_dirty = True
                new_claims.append(
                    {
                        "slot": int(slot),
                        "stage": None if stage is None else str(stage),
                        "step": None if step is None else int(step),
                        "source": None if src_val is None else str(src_val),
                        "block_size": int(block_size),
                    }
                )
                maybe_lock_cpu(slot)

            for b in range(bsz):
                x = keys_cpu[b]
                src = doc_source(b)
                if (
                    rslot is not None
                    and src is not None
                    and src in replay_src_set
                    and bool(active_mask[rslot].item())
                ):
                    out.append(rslot)
                    if not bool(filled[rslot].item()):
                        claim_slot_cpu(rslot, x, src_val=src)
                    else:
                        update_slot_cpu(rslot, x)
                    continue
                sims = centroids @ x
                avail = filled & task_mask
                free_mask = task_mask & ~filled
                free_idx = free_mask.nonzero()
                free = int(free_idx[0].item()) if int(free_idx.numel()) else None
                # probation window: force docs close to a freshly seeded slot
                prob_sims = sims.masked_fill(~(avail & (probation > 0)), neg_inf)
                if bool((probation > 0).any()) and float(prob_sims.max()) >= margin:
                    slot = int(torch.argmax(prob_sims).item())
                    out.append(slot)
                    update_slot_cpu(slot, x)
                    probation[slot] = torch.clamp_min(probation[slot] - 1, 0)
                    probation_dirty = True
                    continue
                if not bool(avail.any()):
                    if free is not None:
                        slot = free
                    else:
                        alt = task_mask.nonzero()
                        if int(alt.numel()) == 0:
                            raise ValueError(
                                "no active task slot available "
                                f"(reserve_replay_slot={rslot}, update={update})"
                            )
                        else:
                            slot = int(alt[0].item())
                    out.append(slot)
                    if free is not None:
                        claim_slot_cpu(free, x, src_val=src)
                    continue
                best = sims.masked_fill(~avail, neg_inf)
                best_slot = int(torch.argmax(best).item())
                best_sim = float(best.max().item())
                below = bool(best_sim < thresh)
                if free is not None and block > 1 and mode == "mean":
                    self._proto_recent.append(x.detach().clone())
                    if len(self._proto_recent) > block:
                        self._proto_recent.pop(0)
                    if len(self._proto_recent) == block:
                        block_mean = torch.stack(
                            [t.detach().to("cpu") for t in self._proto_recent], dim=0
                        ).mean(dim=0)
                        block_mean = torch.nn.functional.normalize(block_mean, dim=-1)
                        block_sims = centroids @ block_mean
                        best_block = block_sims.masked_fill(~avail, neg_inf)
                        if float(best_block.max().item()) < thresh:
                            claim_slot_cpu(
                                free,
                                block_mean.detach(),
                                block_size=block,
                                src_val=src,
                            )
                            self._proto_recent.clear()
                            out.append(free)
                            continue
                    update_slot_cpu(best_slot, x)
                    out.append(best_slot)
                    continue
                if free is not None and below:
                    if block <= 1:
                        out.append(free)
                        claim_slot_cpu(free, x, src_val=src)
                        continue
                    self._proto_pending.append(x.detach().clone())
                    if len(self._proto_pending) > block:
                        self._proto_pending.pop(0)
                    self._proto_streak += 1
                    if self._proto_streak >= block:
                        seed = torch.stack(
                            [
                                t.detach().to("cpu")
                                for t in self._proto_pending[-block:]
                            ],
                            dim=0,
                        ).mean(dim=0)
                        seed = torch.nn.functional.normalize(seed, dim=-1)
                        claim_slot_cpu(
                            free, seed.detach(), block_size=block, src_val=src
                        )
                        self._proto_streak = 0
                        self._proto_pending.clear()
                        out.append(free)
                        continue
                    update_slot_cpu(best_slot, x)
                    out.append(best_slot)
                    continue
                if not below:
                    self._proto_streak = 0
                    self._proto_pending.clear()
                    self._proto_recent.clear()
                out.append(best_slot)
                update_slot_cpu(best_slot, x)

            if centroids_dirty:
                self.proto_centroids.copy_(centroids)
            if counts_dirty:
                self.proto_counts.copy_(counts)
            if filled_dirty:
                self.proto_filled.copy_(filled)
            if locked_dirty:
                self.proto_locked.copy_(locked)
            if probation_dirty:
                self.proto_probation.copy_(probation)
            if new_claims:
                self.proto_claim_log.extend(new_claims)
        idx = torch.tensor(out, dtype=torch.long, device=orig_device).reshape(-1, 1)
        self._proto_idx = idx.detach()
        self._proto_idx_pinned = False
        self._last_proto_slots = list(out)
        return idx

    def seed_centroid(
        self,
        slot: int,
        key,
        *,
        stage: Any = None,
        step: Any = None,
        source: Any = "spawn_seed",
    ) -> None:
        """Spawn hook: seed ``slot`` from a frozen-base key and open probation."""
        torch = _torch()
        with torch.no_grad():
            x = self._normalize(key.reshape(1, -1))[0]
            self.proto_centroids[int(slot)].copy_(x)
            self.proto_counts[int(slot)] = 1
            self.proto_filled[int(slot)] = True
            self.proto_locked[int(slot)] = False
            if int(self.config.probation_docs) > 0:
                self.proto_probation[int(slot)] = int(self.config.probation_docs)
        self.proto_claim_log.append(
            {
                "slot": int(slot),
                "stage": None if stage is None else str(stage),
                "step": None if step is None else int(step),
                "source": None if source is None else str(source),
                "block_size": 1,
            }
        )
        self._maybe_lock(int(slot))

    def end_stage(self, stage: Any = None) -> None:
        """Boundary hook: optional lock-at-stage-end and block-state reset."""
        torch = _torch()
        with torch.no_grad():
            if bool(self.config.lock_at_stage_end):
                lock_mask = self.proto_filled & self.active_mask
                if self.config.reserve_replay_slot is not None:
                    lock_mask = lock_mask.clone()
                    lock_mask[int(self.config.reserve_replay_slot)] = False
                self.proto_locked[lock_mask] = True
        self._proto_streak = 0
        self._proto_pending.clear()
        self._proto_recent.clear()

    def reset_proto(self, *, reset_mean: bool = False) -> None:
        torch = _torch()
        with torch.no_grad():
            self.proto_centroids.zero_()
            self.proto_counts.zero_()
            self.proto_filled.fill_(False)
            self.proto_locked.fill_(False)
            self.proto_probation.zero_()
            if reset_mean and hasattr(self, "proto_mean"):
                self.proto_mean.zero_()
        self._proto_idx = None
        self._proto_idx_pinned = False
        self.proto_claim_log = []
        self._proto_streak = 0
        self._proto_pending.clear()
        self._proto_recent.clear()

    def proto_report(self) -> dict[str, Any]:
        torch = _torch()
        occupied = self.proto_filled & self.active_mask
        locked_mask = [bool(v) for v in self.proto_locked.tolist()]
        return {
            "mode": "proto",
            "layer": int(self.config.proto_layer),
            "sim_threshold": float(self.config.sim_threshold),
            "centroid_update": str(self.config.centroid_update),
            "ema_beta": float(self.config.ema_beta),
            "ema_mode": str(self.config.ema_mode),
            "probation_docs": int(self.config.probation_docs),
            "probation_margin": float(self.config.probation_margin),
            "claim_block": int(self.config.claim_block),
            "claim_block_mode": str(self.config.claim_block_mode),
            "lock_after_updates": int(self.config.lock_after_updates),
            "lock_at_stage_end": bool(self.config.lock_at_stage_end),
            "reserve_replay_slot": (
                None
                if self.config.reserve_replay_slot is None
                else int(self.config.reserve_replay_slot)
            ),
            "replay_sources": list(self.config.replay_sources),
            "active_slots": int(self.active_mask.sum().item()),
            "filled_slots": int(occupied.sum().item()),
            "proto_mean_norm": float(self.proto_mean.norm().item()),
            "centered": bool(self.proto_mean.abs().max().item() > 0),
            "counts": [int(v) for v in self.proto_counts.tolist()],
            "filled_mask": [bool(v) for v in self.proto_filled.tolist()],
            "locked_mask": locked_mask,
            "lock_flags": list(locked_mask),
            "locked_slots": [i for i, v in enumerate(locked_mask) if v],
            "claims": [dict(claim) for claim in self.proto_claim_log],
            "centroids": [
                [float(value) for value in row]
                for row in self.proto_centroids.detach().cpu().tolist()
            ],
            "centroid_data_ptrs": [int(self.proto_centroids.data_ptr())],
        }

    def pin_proto_slot(self, slot: int, *, device=None) -> None:
        """Explicitly pin a single proto slot for uniform batched evaluation."""
        torch = _torch()
        target_device = self.proto_centroids.device if device is None else device
        self._proto_idx = torch.tensor(
            [[int(slot)]], dtype=torch.long, device=target_device
        )
        self._proto_idx_pinned = True

    def clear_proto_pin(self) -> None:
        """Clear any explicit single-slot proto pin."""
        self._proto_idx_pinned = False

    def _route_proto(self, pooled) -> RouterOutput:
        torch = _torch()
        bsz = int(pooled.shape[0])
        idx = self._proto_idx
        if (
            idx is not None
            and int(idx.shape[0]) == 1
            and bsz > 1
            and bool(getattr(self, "_proto_idx_pinned", False))
        ):
            # Broadcast only an explicitly pinned single-slot route [1, 1] -> [B, 1]
            # for uniform batched chunk/query evaluation without copying.
            idx = idx.expand(bsz, -1)
        elif idx is None or int(idx.shape[0]) != bsz:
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

    def normalized_prototypes(self):
        """Unit-norm prototype vectors ``(K, d_model)`` in FP32 for CL handoff."""
        torch = _torch()
        if not self.is_cosine or self.cosine_weight is None:
            raise RuntimeError("normalized_prototypes() requires mode='cosine'")
        return torch.nn.functional.normalize(self.cosine_weight.detach().float(), dim=-1)

    def update_balance_bias(self, counts) -> None:
        """DeepSeek-style aux-loss-free bias update (host-side, no_grad).

        Nudges each active expert's non-grad selection bias up when its load
        is below uniform and down when above uniform; zero-centered and clipped
        in place so buffer ``data_ptr`` never changes.
        """
        torch = _torch()
        if not self.is_cosine or not self.config.aux_loss_free_balance:
            return
        rate = float(self.config.bias_update_rate)
        if rate <= 0.0:
            return
        clip = float(self.config.balance_bias_clip)
        with torch.no_grad():
            c = torch.as_tensor(
                counts, dtype=torch.float32, device=self.cosine_bias.device
            ).reshape(-1)
            mask = self.active_mask.to(dtype=torch.float32)
            n_active = mask.sum().clamp_min(1.0)
            total = (c * mask).sum()
            if float(total.item()) <= 0.0:
                return
            target = total / n_active
            err = ((target - c) / target.clamp_min(1.0)).clamp(-1.0, 1.0)
            updated = (self.cosine_bias + rate * err * mask).clamp(-clip, clip)
            mean_active = (updated * mask).sum() / n_active
            updated = (updated - mean_active) * mask
            self.cosine_bias.copy_(updated)

    def _route_cosine(self, pooled, *, labels=None, step=0) -> RouterOutput:
        """Static-shape, FP32 cosine-linear routing with STE top-k weights.

        Forward applies exact unit-weight routing for top-1 (matching hard
        ``proto`` routing at Phase 4b CL handoff with zero scale mismatch),
        while the straight-through term ``raw_w - raw_w.detach()`` lets LM loss
        gradients flow directly into the prototype directions ``w_k``.
        """
        torch = _torch()
        h = torch.nn.functional.normalize(pooled.float(), dim=-1)
        w = torch.nn.functional.normalize(self.cosine_weight.float(), dim=-1)
        cos_sim = h @ w.T
        logits = float(self.config.cosine_scale) * cos_sim
        mask = self.active_mask
        neg_inf = float("-inf")
        logits_masked = logits.masked_fill(~mask, neg_inf)
        probs = torch.softmax(logits_masked, dim=-1)

        lam = self._warmup_lambda(step)
        if int(self.config.warmup_steps) > 0:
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
                raise ValueError(
                    f"labels.numel()={int(labels.numel())} does not match "
                    f"probs.shape[0]={int(probs.shape[0])}"
                )

        if self.config.aux_loss_free_balance and labels is None:
            sel_logits = (logits + self.cosine_bias).masked_fill(~mask, neg_inf)
            sel_scores = torch.softmax(sel_logits, dim=-1)
        else:
            sel_scores = probs

        if labels is not None:
            valid = labels >= 0
            onehot = torch.nn.functional.one_hot(
                labels.clamp_min(0), int(probs.shape[-1])
            ).to(probs.dtype)
            sel_scores = torch.where(valid[:, None], onehot, sel_scores)
            probs = torch.where(valid[:, None], onehot, probs)

        top_idx, _ = topk_deterministic(sel_scores, int(self.config.top_k))
        raw_w = probs.gather(-1, top_idx)
        norm_w = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(raw_w.dtype).tiny
        )
        # Straight-through estimator: exact normalized hard weight in forward,
        # live softmax gradient in backward so LM loss trains w_k directly.
        top_weights = norm_w + (raw_w - raw_w.detach())

        if self.config.aux_loss_free_balance:
            aux = None
        else:
            aux = switch_aux_loss(probs, top_idx, float(self.config.aux_alpha))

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

    def route(self, pooled, *, labels=None, step=0) -> RouterOutput:
        """Route a batch of pooled document vectors.

        ``pooled`` is ``(B, d_model)``; ``labels`` is an optional ``(B,)`` long
        tensor where ``>= 0`` forces that expert (oracle / label-routed replay)
        and ``-1`` routes freely.
        """
        torch = _torch()
        if self.is_proto:
            return self._route_proto(pooled)
        if self.is_cosine:
            return self._route_cosine(pooled, labels=labels, step=step)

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
                raise ValueError(
                    f"labels.numel()={int(labels.numel())} does not match "
                    f"probs.shape[0]={int(probs.shape[0])}"
                )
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
    "PROTO_CLAIM_MODES",
    "PROTO_EMA_MODES",
    "PROTO_UPDATE_RULES",
    "ROUTER_MODES",
    "RouterConfig",
    "RouterOutput",
    "capacity_mask",
    "switch_aux_loss",
    "topk_deterministic",
]
