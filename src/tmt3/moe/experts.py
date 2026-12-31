"""Resident-stack Adapter-MoE for the Phase 4b harness.

Layout
------
Every expert is a Phase 4a LoRA adapter (same seven targets, same fan-in /
fan-out) but the parameters live in ONE pre-allocated tensor per target and
layer, shaped ``(K, ...)``::

    A: (K, r, fan_in)      B: (K, fan_out, r)

so ``torch.compile`` sees a single static graph regardless of which expert is
routed.  The hook body selects experts by tensor gather (``A[top_idx]``) and
combines them with the router weights - no Python dict switch, no
data-dependent shape::

    y = base(x) + scale * sum_j w_j * ((x @ A[e_j]^T) @ B[e_j]^T)

Routing is per packed window/document: the embedding forward hook pools the
embedding output over the sequence (``mean``), the router decides, and every
later projection hook reuses that one decision.

Hot-swap contract
-----------------
``hotswap_expert_`` / ``hotswap_slot_`` copy values with ``param.data[index]
.copy_()`` into the existing pre-allocated tensor: parameter identity, shape,
storage, dtype and ``data_ptr`` never change (the Phase 4a contract).  A
``SlotManager`` keeps ``S < K`` physical slots and swaps experts in between
optimizer steps from host-RAM snapshots; slot mode is eager-only (the swap
decision is host-side), while the default resident mode is compile-safe.

Optimizer isolation
-------------------
A gather touches only the selected experts, so an untrained expert's gradient
slices are exactly zero - but AdamW would still apply decoupled weight decay
(and stale moments) to them.  ``protect_unselected`` / ``restore_unselected``
snapshot those slices (weights and moments) around ``optimizer.step()``, so an
expert that was not routed in a step is bit-unchanged.
"""

from __future__ import annotations

import hashlib
import math
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from tmt3.cl import lora as lora_mod
from tmt3.cl.prefix_routing import pool_prefix_hidden_fp32, slice_prefix_ids
from tmt3.moe import router as router_mod
from tmt3.train import pretrain


class _ParityCache(dict[tuple[int, int], float]):
    """Two-part parity keys with read compatibility for shape-qualified keys."""

    def __init__(self, shapes: dict[tuple[int, int], tuple[int, ...]]):
        super().__init__()
        self._shapes = shapes

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 3:
            base_key = (key[0], key[1])
            if self._shapes.get(key, self._shapes.get(base_key)) != key[2]:
                raise KeyError(key)
            key = key if dict.__contains__(self, key) else base_key
        return super().__getitem__(key)


def _torch():
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError(
            "the Phase 4b Adapter-MoE needs torch; install it or point "
            "TMT_TORCH_SITE at the offline CPU build"
        )
    return torch


@dataclass(frozen=True)
class ExpertConfig:
    """Geometry and routing policy of one resident expert stack."""

    n_experts: int = 4
    max_experts: int | None = None
    rank: int = 16
    alpha: float = 32.0
    targets: tuple[str, ...] = lora_mod.LORA_TARGETS
    top_k: int = 1
    routing: str = "learned"
    warmup_steps: int = 0
    aux_alpha: float = 0.01
    capacity_factor: float | None = None
    slot_count: int | None = None
    seed: int = 0
    # -- proto router (only read when routing == "proto") ------------------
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
    # -- optional per-expert geometry (mixed-rank arms, e.g. B0_AASYM) -----
    expert_ranks: tuple[int, ...] | None = None
    expert_alphas: tuple[float, ...] | None = None
    #: Bound on the frozen-base key cache (one pooled key per unique window).
    key_cache_max: int = 65_536
    # -- split-trunk / Phase 3.5 upcycling (0 / False = legacy Phase 4b) ---
    split_layer: int = 0
    use_shared_expert: bool = False
    shared_rank: int | None = None
    shared_alpha: float | None = None
    adapter_dropout: float = 0.0
    cosine_scale: float = 16.0
    aux_loss_free_balance: bool = False
    bias_update_rate: float = 0.01
    balance_bias_clip: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.n_experts, bool) or not isinstance(self.n_experts, int) or self.n_experts < 1:
            raise ValueError(f"n_experts must be a positive int, got {self.n_experts!r}")
        allocated = self.allocated_experts
        if allocated < self.n_experts:
            raise ValueError(
                f"max_experts ({allocated}) must be >= n_experts ({self.n_experts})"
            )
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"rank must be a positive int, got {self.rank!r}")
        if not (float(self.alpha) > 0):
            raise ValueError(f"alpha must be positive, got {self.alpha!r}")
        if self.routing not in router_mod.ROUTER_MODES:
            raise ValueError(
                f"routing must be one of {router_mod.ROUTER_MODES}, got {self.routing!r}"
            )
        if self.slot_count is not None:
            if not 1 <= int(self.slot_count) <= allocated:
                raise ValueError(
                    f"slot_count must be in [1, {allocated}], got {self.slot_count}"
                )
        if self.expert_ranks is not None:
            ranks = tuple(int(v) for v in self.expert_ranks)
            if len(ranks) != allocated:
                raise ValueError(
                    f"expert_ranks must have {allocated} entries, got {len(ranks)}"
                )
            if any(v < 1 for v in ranks):
                raise ValueError(f"expert_ranks must be positive, got {ranks}")
            object.__setattr__(self, "expert_ranks", ranks)
        if self.expert_alphas is not None:
            alphas = tuple(float(v) for v in self.expert_alphas)
            if len(alphas) != allocated:
                raise ValueError(
                    f"expert_alphas must have {allocated} entries, got {len(alphas)}"
                )
            if any(not math.isfinite(v) or v <= 0 for v in alphas):
                raise ValueError(f"expert_alphas must be positive, got {alphas}")
            object.__setattr__(self, "expert_alphas", alphas)
        if isinstance(self.key_cache_max, bool) or int(self.key_cache_max) < 1:
            raise ValueError(
                f"key_cache_max must be a positive int, got {self.key_cache_max!r}"
            )
        if isinstance(self.split_layer, bool) or int(self.split_layer) < 0:
            raise ValueError(
                f"split_layer must be a non-negative int, got {self.split_layer!r}"
            )
        if not (0.0 <= float(self.adapter_dropout) < 1.0):
            raise ValueError(
                f"adapter_dropout must be in [0, 1), got {self.adapter_dropout!r}"
            )
        if self.shared_rank is not None and (
            isinstance(self.shared_rank, bool) or int(self.shared_rank) < 1
        ):
            raise ValueError(f"shared_rank must be a positive int, got {self.shared_rank!r}")
        if self.shared_alpha is not None and not (float(self.shared_alpha) > 0.0):
            raise ValueError(f"shared_alpha must be positive, got {self.shared_alpha!r}")

    @property
    def resolved_ranks(self) -> tuple[int, ...]:
        if self.expert_ranks is not None:
            return tuple(int(v) for v in self.expert_ranks)
        return tuple(int(self.rank) for _ in range(self.allocated_experts))

    @property
    def resolved_alphas(self) -> tuple[float, ...]:
        if self.expert_alphas is not None:
            return tuple(float(v) for v in self.expert_alphas)
        return tuple(float(self.alpha) for _ in range(self.allocated_experts))

    @property
    def allocated_experts(self) -> int:
        return int(self.max_experts if self.max_experts is not None else self.n_experts)

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)

    def router_config(self) -> router_mod.RouterConfig:
        return router_mod.RouterConfig(
            n_experts=self.allocated_experts,
            top_k=int(self.top_k),
            mode=str(self.routing),
            warmup_steps=int(self.warmup_steps),
            aux_alpha=float(self.aux_alpha),
            capacity_factor=self.capacity_factor,
            proto_layer=int(self.proto_layer),
            sim_threshold=float(self.sim_threshold),
            ema_beta=float(self.ema_beta),
            centroid_update=str(self.centroid_update),
            ema_mode=str(self.ema_mode),
            probation_docs=int(self.probation_docs),
            probation_margin=float(self.probation_margin),
            claim_block=int(self.claim_block),
            claim_block_mode=str(self.claim_block_mode),
            lock_after_updates=int(self.lock_after_updates),
            lock_at_stage_end=bool(self.lock_at_stage_end),
            reserve_replay_slot=self.reserve_replay_slot,
            replay_sources=tuple(self.replay_sources),
            cosine_scale=float(self.cosine_scale),
            aux_loss_free_balance=bool(self.aux_loss_free_balance),
            bias_update_rate=float(self.bias_update_rate),
            balance_bias_clip=float(self.balance_bias_clip),
        )


def gathered_delta(x, a, b, top_idx, top_weights, scale: float):
    """Weighted LoRA delta for gathered experts (static shapes).

    ``x`` ``(B, T, in)``; ``a`` ``(K, r, in)``; ``b`` ``(K, out, r)``;
    ``top_idx`` / ``top_weights`` ``(B, k)``.  Returns ``(B, T, out)``.
    """
    torch = _torch()
    a_sel = a[top_idx]                       # (B, k, r, in) - tensor gather
    b_sel = b[top_idx]                       # (B, k, out, r)
    xa = torch.einsum("bti,bkri->bktr", x, a_sel)
    y = torch.einsum("bktr,bkor->bkto", xa, b_sel)  # (B, k, T, out)
    return (y * top_weights[:, :, None, None]).sum(dim=1) * float(scale)


class _BlockExperts(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """Resident ``(K, ...)`` adapter tensors of one block (all seven targets)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int,
        rank: int,
        targets: Sequence[str],
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch = _torch()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.n_experts = int(n_experts)
        self.rank = int(rank)
        self.targets = tuple(targets)
        shapes = lora_mod._shapes(self.d_model, self.d_ff, self.rank)
        for target in lora_mod.LORA_TARGETS:
            if target not in self.targets:
                continue
            a_shape = shapes[f"{target}_A"]
            b_shape = shapes[f"{target}_B"]
            self.register_parameter(
                f"{target}_A",
                torch.nn.Parameter(torch.empty((self.n_experts,) + a_shape, dtype=torch.float32)),
            )
            self.register_parameter(
                f"{target}_B",
                torch.nn.Parameter(torch.zeros((self.n_experts,) + b_shape, dtype=torch.float32)),
            )
        self.reset_parameters(seed=seed)

    def reset_parameters(self, *, seed: int = 0) -> None:
        """LoRA init per expert: A uniform, B zero, a distinct RNG per expert.

        Distinct A draws break the expert symmetry at step 1 (equal B=0 still
        gives each expert a different gradient through its A).
        """
        torch = _torch()
        with torch.no_grad():
            for target in self.targets:
                a = getattr(self, f"{target}_A")
                b = getattr(self, f"{target}_B")
                fan_in = int(a.shape[-1])
                bound = 1.0 / math.sqrt(float(fan_in))
                for expert in range(self.n_experts):
                    generator = torch.Generator().manual_seed(
                        int(seed) + 1009 * expert + 7 * fan_in
                    )
                    a[expert].uniform_(-bound, bound, generator=generator)
                b.zero_()

    def target_names(self) -> list[str]:
        return [target for target in lora_mod.LORA_TARGETS if target in self.targets]

    def logical_locations(self, expert: int) -> dict[str, tuple[Any, int]]:
        return {
            name: (param, int(expert)) for name, param in self.named_parameters()
        }

    def export_expert(self, expert: int) -> dict[str, Any]:
        out = {}
        for name, (param, index) in self.logical_locations(expert).items():
            out[name] = param.detach()[index].clone()
        return out

    def unselected_slices(self, selected: set[int]):
        keep = [e for e in range(self.n_experts) if e not in selected]
        if not keep:
            return
        for _, param in self.named_parameters():
            yield param, keep

    def per_expert_param_counts(self) -> list[int]:
        total = sum(p.numel() for p in self.parameters())
        if total % self.n_experts:
            raise RuntimeError("resident expert parameter count is not divisible by K")
        return [total // self.n_experts] * self.n_experts


class _MixedRankBlockExperts(
    pretrain.torch.nn.Module if pretrain.torch is not None else object
):
    """Resident adapter tensors with a per-expert rank (mixed-rank arms).

    Experts are grouped by rank so each rank still gets contiguous tensors
    shaped ``(group_size, ...)``; parameter accounting is exact: an r16 expert
    contributes r16 tensors and an r64 expert contributes r64 tensors (no
    padding in the parameters).  Unless set_active_experts selects a single
    rank, for top-k=1 dispatch the rank groups are
    zero-padded to ``max(ranks)`` on the fly into one static tensor per target
    and gathered with a precomputed row lookup, so one gather + einsum pair
    covers every expert (and unused rank groups still receive zero gradients
    through the padding concatenation).  The original per-group masked loop
    remains as :meth:`_delta_for_target_grouped` for top-k > 1 and for
    sub-16 ranks, where changing the BLAS reduction width is not bit-exact.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int,
        ranks: Sequence[int],
        alphas: Sequence[float],
        targets: Sequence[str],
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch = _torch()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.n_experts = int(n_experts)
        self.ranks = tuple(int(r) for r in ranks)
        self.alphas = tuple(float(a) for a in alphas)
        if len(self.ranks) != self.n_experts or len(self.alphas) != self.n_experts:
            raise ValueError("mixed-rank geometry must match n_experts")
        self.scales = tuple(
            float(alpha) / float(rank)
            for rank, alpha in zip(self.ranks, self.alphas)
        )
        self.rank = max(self.ranks)
        self.targets = tuple(targets)
        self._groups: list[dict[str, Any]] = []
        seen: dict[int, list[int]] = {}
        for expert, rank in enumerate(self.ranks):
            seen.setdefault(rank, []).append(expert)
        for rank, experts in seen.items():
            shapes = lora_mod._shapes(self.d_model, self.d_ff, rank)
            params: dict[str, Any] = {}
            for target in lora_mod.LORA_TARGETS:
                if target not in self.targets:
                    continue
                a_shape = shapes[f"{target}_A"]
                b_shape = shapes[f"{target}_B"]
                a_name = f"{target}_A_r{rank}"
                b_name = f"{target}_B_r{rank}"
                self.register_parameter(
                    a_name,
                    torch.nn.Parameter(
                        torch.empty((len(experts),) + a_shape, dtype=torch.float32)
                    ),
                )
                self.register_parameter(
                    b_name,
                    torch.nn.Parameter(
                        torch.zeros((len(experts),) + b_shape, dtype=torch.float32)
                    ),
                )
                params[f"{target}_A"] = getattr(self, a_name)
                params[f"{target}_B"] = getattr(self, b_name)
            lookup = torch.full((self.n_experts,), -1, dtype=torch.long)
            scales = torch.zeros((len(experts),), dtype=torch.float32)
            for pos, expert in enumerate(experts):
                lookup[int(expert)] = pos
                scales[pos] = float(self.scales[int(expert)])
            lookup_name = f"_lookup_r{rank}"
            scales_name = f"_scales_r{rank}"
            # On CPU reject a bad manual hint synchronously. On CUDA keep
            # the lookup's -1 (a valid final row) and poison its scale so
            # misuse cannot corrupt the device context or silently misroute.
            self.register_buffer(
                f"_stage_scales_r{rank}",
                torch.cat((scales, scales.new_full((1,), float("nan")))),
                persistent=False,
            )
            self.register_buffer(
                f"_stage_lookup_r{rank}",
                lookup.masked_fill(lookup < 0, len(experts)),
                persistent=False,
            )
            self.register_buffer(lookup_name, lookup, persistent=False)
            self.register_buffer(scales_name, scales, persistent=False)
            self._groups.append(
                {
                    "rank": int(rank),
                    "experts": tuple(experts),
                    "params": params,
                    "lookup_name": lookup_name,
                    "scales_name": scales_name,
                }
            )
        self._groups_by_rank = {g["rank"]: g for g in self._groups}
        self._active_rank_hint: int | None = None
        # Static padded-dispatch metadata: per-target zero padding buffers and
        # one unified expert -> concatenated-row lookup / scale table.  The
        # padded path is enabled only when every rank is >= 16 (CPU BLAS
        # reduction-width parity; small ranks keep the original grouped loop).
        self._packed_dispatch = min(self.ranks) >= 16
        self._packed: dict[str, dict[str, Any]] = {}
        if self._packed_dispatch:
            for target in self.targets:
                a_entries: list[tuple[Any, str | None]] = []
                b_entries: list[tuple[Any, str | None]] = []
                for group in self._groups:
                    rank = int(group["rank"])
                    pad = self.rank - rank
                    a = group["params"][f"{target}_A"]
                    b = group["params"][f"{target}_B"]
                    zero_a_name: str | None = None
                    zero_b_name: str | None = None
                    if pad > 0:
                        zero_a_name = f"_zero_{target}_A_r{rank}"
                        zero_b_name = f"_zero_{target}_B_r{rank}"
                        self.register_buffer(
                            zero_a_name,
                            torch.zeros(
                                (int(a.shape[0]), pad, int(a.shape[2])),
                                dtype=a.dtype,
                            ),
                            persistent=False,
                        )
                        self.register_buffer(
                            zero_b_name,
                            torch.zeros(
                                (int(b.shape[0]), int(b.shape[1]), pad),
                                dtype=b.dtype,
                            ),
                            persistent=False,
                        )
                    a_entries.append((a, zero_a_name))
                    b_entries.append((b, zero_b_name))
                self._packed[target] = {
                    "a": tuple(a_entries),
                    "b": tuple(b_entries),
                }
            packed_lookup = torch.empty((self.n_experts,), dtype=torch.long)
            packed_scales = torch.empty((self.n_experts,), dtype=torch.float32)
            row = 0
            for group in self._groups:
                for expert in group["experts"]:
                    packed_lookup[int(expert)] = row
                    packed_scales[row] = float(self.scales[int(expert)])
                    row += 1
            if row != self.n_experts:  # pragma: no cover - invariant
                raise RuntimeError(
                    "mixed-rank expert groups do not cover K experts"
                )
            self.register_buffer(
                "_packed_lookup", packed_lookup, persistent=False
            )
            self.register_buffer(
                "_packed_scales", packed_scales, persistent=False
            )
        self.reset_parameters(seed=seed)

    def reset_parameters(self, *, seed: int = 0) -> None:
        torch = _torch()
        with torch.no_grad():
            for group in self._groups:
                for target in self.targets:
                    a = group["params"][f"{target}_A"]
                    b = group["params"][f"{target}_B"]
                    fan_in = int(a.shape[-1])
                    bound = 1.0 / math.sqrt(float(fan_in))
                    for pos, expert in enumerate(group["experts"]):
                        generator = torch.Generator().manual_seed(
                            int(seed) + 1009 * int(expert) + 7 * fan_in
                        )
                        a[pos].uniform_(-bound, bound, generator=generator)
                    b.zero_()

    def target_names(self) -> list[str]:
        return [target for target in lora_mod.LORA_TARGETS if target in self.targets]

    def logical_locations(self, expert: int) -> dict[str, tuple[Any, int]]:
        for group in self._groups:
            experts = group["experts"]
            if int(expert) in experts:
                pos = experts.index(int(expert))
                return {
                    name: (param, pos)
                    for name, param in group["params"].items()
                }
        raise IndexError(f"expert {expert} outside mixed-rank block")

    def logical_scale(self, expert: int) -> float:
        """LoRA scale ``alpha/rank`` of one expert (varies with its rank)."""
        return float(self.scales[int(expert)])

    def export_expert(self, expert: int) -> dict[str, Any]:
        out = {}
        for name, (param, index) in self.logical_locations(expert).items():
            out[name] = param.detach()[index].clone()
        return out

    def unselected_slices(self, selected: set[int]):
        for group in self._groups:
            experts = group["experts"]
            keep = [
                pos for pos, expert in enumerate(experts)
                if int(expert) not in selected
            ]
            if not keep:
                continue
            for param in group["params"].values():
                yield param, keep

    def per_expert_param_counts(self) -> list[int]:
        counts = [0] * self.n_experts
        for group in self._groups:
            per_unit = sum(
                int(math.prod(int(d) for d in param.shape[1:]))
                for param in group["params"].values()
            )
            for expert in group["experts"]:
                counts[int(expert)] = per_unit
        return counts

    def _delta_for_target_grouped(self, x, target: str, top_idx, top_weights):
        """Per-group masked dispatch (top-k > 1 / small-rank exact path)."""
        torch = _torch()
        if target not in self.targets:
            raise ValueError(f"mixed-rank block has no target {target!r}")
        out = None
        for group in self._groups:
            a = group["params"][f"{target}_A"]
            b = group["params"][f"{target}_B"]
            lookup = getattr(self, group["lookup_name"])
            scale_table = getattr(self, group["scales_name"]).to(
                dtype=top_weights.dtype, device=top_weights.device
            )
            mapped = lookup[top_idx]
            valid = mapped >= 0
            safe = mapped.clamp_min(0)
            a_sel = a[safe]
            b_sel = b[safe]
            xa = torch.einsum("bti,bkri->bktr", x, a_sel)
            y = torch.einsum("bktr,bkor->bkto", xa, b_sel)
            weights = (
                top_weights
                * valid.to(top_weights.dtype)
                * scale_table[safe]
            )
            contrib = (y * weights[:, :, None, None]).sum(dim=1)
            out = contrib if out is None else out + contrib
        if out is None:
            raise ValueError(f"mixed-rank block has no target {target!r}")
        return out

    def set_active_experts(self, experts: Sequence[int] | None) -> None:
        """Declare all possible routes (including replay) before a stage.

        Pass host IDs or None to clear. Frozen experts can still be routed,
        so ExpertStack uses actual assignments, never gradient masks.
        Dynamo specializes on rank, never the specific subset of expert IDs.
        """
        ranks = set()
        for expert in () if experts is None else experts:
            if (
                isinstance(expert, bool)
                or not isinstance(expert, int)
                or not 0 <= expert < self.n_experts
            ):
                raise ValueError(f"invalid stage expert {expert!r}")
            ranks.add(self.ranks[expert])
        self._active_rank_hint = ranks.pop() if len(ranks) == 1 else None

    def delta_for_target(self, x, target: str, top_idx, top_weights):
        torch = _torch()
        rank = self._active_rank_hint
        if rank is not None and target in self.targets:
            group = self._groups_by_rank[rank]
            a = group["params"][f"{target}_A"]
            b = group["params"][f"{target}_B"]
            if top_idx.is_cuda:
                scales = getattr(self, f"_stage_scales_r{rank}")
                mapped = getattr(self, group["lookup_name"])[top_idx]
            else:
                scales = getattr(self, group["scales_name"])
                mapped = getattr(self, f"_stage_lookup_r{rank}")[top_idx]
            # Preserve zero (rather than absent) gradients for unused groups
            # without reading parameter values or padding the contraction.
            for group in self._groups:
                if group["rank"] != rank:
                    params = group["params"]
                    zero = params[f"{target}_A"][:0].sum() + params[f"{target}_B"][:0].sum()
                    scales = scales + zero
            a_sel, b_sel = a[mapped], b[mapped]
        else:
            if not self._packed_dispatch or int(top_idx.shape[-1]) != 1:
                return self._delta_for_target_grouped(
                    x, target, top_idx, top_weights
                )
            packed = self._packed.get(target)
            if packed is None:
                raise ValueError(f"mixed-rank block has no target {target!r}")
            a_parts = [
                a if zero_name is None
                else torch.cat((a, getattr(self, zero_name)), dim=1)
                for a, zero_name in packed["a"]
            ]
            b_parts = [
                b if zero_name is None
                else torch.cat((b, getattr(self, zero_name)), dim=2)
                for b, zero_name in packed["b"]
            ]
            a_all = a_parts[0] if len(a_parts) == 1 else torch.cat(a_parts, dim=0)
            b_all = b_parts[0] if len(b_parts) == 1 else torch.cat(b_parts, dim=0)
            mapped = self._packed_lookup[top_idx]
            a_sel = a_all[mapped]
            b_sel = b_all[mapped]
            scales = self._packed_scales
        xa = torch.einsum("bti,bkri->bktr", x, a_sel)
        y = torch.einsum("bktr,bkor->bkto", xa, b_sel)
        scale_table = scales.to(
            dtype=top_weights.dtype, device=top_weights.device
        )
        weights = top_weights * scale_table[mapped]
        return (y * weights[:, :, None, None]).sum(dim=1)


class ExpertStack(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """Resident Adapter-MoE: ``(K, ...)`` experts + pooled-context router."""

    def __init__(self, model, config: ExpertConfig | None = None) -> None:
        super().__init__()
        torch = _torch()
        self.config = config or ExpertConfig()
        self.d_model, self.d_ff = lora_mod._block_shapes(model)
        self.n_experts = int(self.config.allocated_experts)
        self.split_layer = int(self.config.split_layer)
        total_layers = len(model.blocks)
        if not 0 <= self.split_layer < total_layers:
            raise ValueError(
                f"split_layer {self.split_layer} outside [0, {total_layers})"
            )
        ranks = self.config.resolved_ranks
        alphas = self.config.resolved_alphas
        blocks = []
        for index in range(self.split_layer, total_layers):
            if len(set(ranks)) == 1:
                blocks.append(
                    _BlockExperts(
                        self.d_model,
                        self.d_ff,
                        self.n_experts,
                        int(ranks[0]),
                        self.config.targets,
                        seed=int(self.config.seed) + index,
                    )
                )
            else:
                blocks.append(
                    _MixedRankBlockExperts(
                        self.d_model,
                        self.d_ff,
                        self.n_experts,
                        ranks,
                        alphas,
                        self.config.targets,
                        seed=int(self.config.seed) + index,
                    )
                )
        self.blocks = torch.nn.ModuleList(blocks)
        self.use_shared_expert = bool(self.config.use_shared_expert)
        if self.use_shared_expert:
            self.shared_rank = int(
                self.config.shared_rank if self.config.shared_rank is not None else self.config.rank
            )
            self.shared_alpha = float(
                self.config.shared_alpha if self.config.shared_alpha is not None else self.config.alpha
            )
            self.shared_scale = self.shared_alpha / float(self.shared_rank)
            self.shared_blocks = torch.nn.ModuleList(
                [
                    _BlockExperts(
                        self.d_model,
                        self.d_ff,
                        1,
                        self.shared_rank,
                        self.config.targets,
                        seed=int(self.config.seed) + 7919 + index,
                    )
                    for index in range(self.split_layer, total_layers)
                ]
            )
        else:
            self.shared_rank = 0
            self.shared_alpha = 0.0
            self.shared_scale = 0.0
            self.shared_blocks = None
        self._shared_folded = False
        self.router = router_mod.MoERouter(self.d_model, self.config.router_config())
        self.router.active_mask.copy_(torch.arange(self.n_experts) < int(self.config.n_experts))
        # -- routing state (buffers so compiled runs see stable objects) ----
        self.register_buffer(
            "active_mask",
            torch.tensor(
                [1.0 if index < self.config.n_experts else 0.0 for index in range(self.n_experts)]
            ),
            persistent=False,
        )
        self.register_buffer("_step", torch.zeros((), dtype=torch.float32), persistent=False)
        # Host-controlled routed-delta gate (0.0 drops routed delta for
        # adapter dropout while keeping base + e_shared active; static buffer
        # so torch.compile sees zero graph breaks or recompiles).
        self.register_buffer("_routed_keep", torch.ones((), dtype=torch.float32), persistent=False)
        self.register_buffer("_shared_idx", torch.zeros((1, 1), dtype=torch.long), persistent=False)
        self.register_buffer("_shared_w", torch.ones((1, 1), dtype=torch.float32), persistent=False)
        self._labels: Any = None
        self._label_policy: int | None = None
        self._hinted_proto_idx: Any = None
        self._top_idx: Any = None
        self._top_weights: Any = None
        self._aux_loss: Any = None
        self._last_output: router_mod.RouterOutput | None = None
        self._metadata: dict[int, dict[str, Any]] = {
            index: {
                "expert_id": index,
                "parent_expert": None,
                "spawn_trigger": "initial_shared_expert" if index == 0 else "preallocated_inactive",
                "trust_tier": "T2" if index == 0 else "T0",
                "task_history": [],
                "status": "active" if index == 0 else "inactive",
                "created_stage": None,
                "created_step": None,
            }
            for index in range(self.n_experts)
        }
        self._parent_state: dict[int, dict[str, Any]] = {}
        self._slots: SlotManager | None = None
        self._hooks: list[Any] = []
        self._attached_model_id: int | None = None
        self._adapters_enabled = True
        self._backups: list[Any] = []
        self._slice_idx_cache: dict[tuple[Any, tuple[int, ...]], Any] = {}
        self._backup_buf_cache: dict[tuple[int, int, str, Any, Any], Any] = {}
        self._last_selected: list[int] = [0]
        self._key_cache: dict[tuple[int, bytes], Any] = {}
        self._key_cache_fp16: dict[tuple[int, bytes], Any] = {}
        self._key_cache_max = int(self.config.key_cache_max)
        self._key_cache_model_ref = None
        self._key_cache_model_fallback = None
        self._key_cache_stats: dict[str, int] = {
            "rows": 0, "hits": 0, "misses": 0, "unique_computed": 0,
        }
        self._early_exit_parity_shapes: dict[tuple[int, int], tuple[int, ...]] = {}
        self._early_exit_parity_fp16_shapes: dict[tuple[int, int], tuple[int, ...]] = {}
        self._early_exit_parity: dict[tuple[int, int], float] = _ParityCache(
            self._early_exit_parity_shapes
        )
        self._early_exit_parity_fp16: dict[tuple[int, int], float] = _ParityCache(
            self._early_exit_parity_fp16_shapes
        )
        self._early_exit_parity_model_ref = None
        self._early_exit_parity_model_fallback = None

    # -- parameter accounting ----------------------------------------------
    def expert_parameter_names(self) -> list[str]:
        return [
            name for name, _ in self.named_parameters() if name.startswith("blocks.")
        ]

    def expert_parameters(self) -> list[Any]:
        return [
            p for name, p in self.named_parameters() if name.startswith("blocks.")
        ]

    def router_parameters(self) -> list[Any]:
        return [p for p in self.router.parameters()]

    def shared_expert_parameters(self) -> list[Any]:
        if self.shared_blocks is None:
            return []
        return [
            p for name, p in self.named_parameters() if name.startswith("shared_blocks.")
        ]

    def shared_expert_parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.shared_expert_parameters()))

    def expert_parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.expert_parameters()))

    def set_routed_keep(self, keep: bool | float) -> None:
        """Set the static routed-delta keep scalar (0.0 = adapter dropout)."""
        with _torch().no_grad():
            self._routed_keep.fill_(float(keep))

    def export_shared_state(self) -> dict[str, Any]:
        """Export the always-on shared expert ``e_shared`` tensors."""
        if self.shared_blocks is None:
            return {}
        torch = _torch()
        with torch.no_grad():
            return {
                name: param.detach().clone()
                for name, param in self.shared_blocks.named_parameters()
            }

    def load_shared_state_(self, state_dict: Mapping[str, Any]) -> None:
        """Load ``e_shared`` tensors in place (data_ptr stable)."""
        if self.shared_blocks is None:
            raise ValueError("stack has no shared expert (use_shared_expert=False)")
        named = dict(self.shared_blocks.named_parameters())
        missing = sorted(set(named) - set(state_dict))
        unknown = sorted(set(state_dict) - set(named))
        if missing or unknown:
            raise ValueError(
                f"shared expert state mismatch: missing {missing[:5]}, unknown {unknown[:5]}"
            )
        with _torch().no_grad():
            for name, param in named.items():
                tensor = state_dict[name]
                if not isinstance(tensor, _torch().Tensor):
                    tensor = _torch().as_tensor(tensor)
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"shared tensor {name!r}: shape {tuple(tensor.shape)} != {tuple(param.shape)}"
                    )
                param.data.copy_(tensor.to(dtype=param.dtype, device=param.device))

    def fold_shared_into_base_(self, model) -> dict[str, Any]:
        """Algebraically fold ``e_shared`` into ``model`` weights in FP32.

        After folding, ``model`` carries ``W' = W + scale * B @ A`` on every
        upper layer ``split_layer..L-1``, and ``e_shared``'s ``B`` matrices are
        zeroed so double-counting cannot occur.  Returns a summary dict
        including ``core_version_hash``.
        """
        torch = _torch()
        if self.shared_blocks is None or self._shared_folded:
            return {
                "folded": False,
                "reason": "no_shared_expert" if self.shared_blocks is None else "already_folded",
                "core_version_hash": compute_core_version_hash(model),
            }
        scale = float(self.shared_scale)
        layers_folded: list[int] = []
        max_delta = 0.0
        with torch.no_grad():
            for offset, model_index in enumerate(
                range(self.split_layer, len(model.blocks))
            ):
                sblock = self.shared_blocks[offset]
                block = model.blocks[model_index].block
                mlp = model.mlps[model_index]
                d = int(block.qkv.out_features) // 3
                for target, slice_idx in (("qkv_q", 0), ("qkv_k", 1), ("qkv_v", 2)):
                    if target not in sblock.targets:
                        continue
                    a = getattr(sblock, f"{target}_A")[0].float()
                    b = getattr(sblock, f"{target}_B")[0].float()
                    delta = (b @ a) * scale
                    w = block.qkv.weight.data
                    w[slice_idx * d : (slice_idx + 1) * d] = (
                        w[slice_idx * d : (slice_idx + 1) * d].float() + delta
                    ).to(w.dtype)
                    max_delta = max(max_delta, float(delta.abs().max().item()))
                    getattr(sblock, f"{target}_B").zero_()
                for target, module in (
                    ("o", block.o),
                    ("gate", mlp.gate),
                    ("up", mlp.up),
                    ("down", mlp.down),
                ):
                    if target not in sblock.targets:
                        continue
                    a = getattr(sblock, f"{target}_A")[0].float()
                    b = getattr(sblock, f"{target}_B")[0].float()
                    delta = (b @ a) * scale
                    w = module.weight.data
                    w.copy_((w.float() + delta).to(w.dtype))
                    max_delta = max(max_delta, float(delta.abs().max().item()))
                    getattr(sblock, f"{target}_B").zero_()
                layers_folded.append(int(model_index))
        self._shared_folded = True
        self._key_cache.clear()
        self._key_cache_fp16.clear()
        self._early_exit_parity.clear()
        self._early_exit_parity_fp16.clear()
        self._early_exit_parity_shapes.clear()
        self._early_exit_parity_fp16_shapes.clear()
        return {
            "folded": True,
            "layers_folded": layers_folded,
            "scale": scale,
            "max_abs_weight_delta": max_delta,
            "core_version_hash": compute_core_version_hash(model),
        }

    def active_expert_parameter_count(self) -> int:
        totals = [0] * self.n_experts
        try:
            for block in self.blocks:
                counts = block.per_expert_param_counts()
                for expert in range(min(self.n_experts, len(counts))):
                    totals[expert] += int(counts[expert])
        except (AttributeError, TypeError):  # pragma: no cover - no blocks
            return 0
        return int(
            sum(
                totals[e]
                for e in range(self.n_experts)
                if float(self.active_mask[e].item()) > 0.0
            )
        )

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def active_expert_count(self) -> int:
        return int(self.active_mask.sum().item())

    # -- expert lifecycle ---------------------------------------------------
    def activate_expert(self, expert_id: int, *, task: str | None = None) -> None:
        self._set_dispatch_hint()
        if not 0 <= int(expert_id) < self.n_experts:
            raise IndexError(f"expert {expert_id} outside [0, {self.n_experts})")
        with _torch().no_grad():
            self.active_mask[int(expert_id)] = 1.0
            self.router.active_mask[int(expert_id)] = True
        meta = self._metadata[int(expert_id)]
        meta["status"] = "active"
        if task is not None and task not in meta["task_history"]:
            meta["task_history"].append(task)

    def deactivate_expert(self, expert_id: int) -> None:
        self._set_dispatch_hint()
        if int(expert_id) == 0:
            raise ValueError("the shared expert 0 cannot be deactivated")
        with _torch().no_grad():
            self.active_mask[int(expert_id)] = 0.0
            self.router.active_mask[int(expert_id)] = False
        self._metadata[int(expert_id)]["status"] = "inactive"

    def expert_metadata(self, expert_id: int) -> dict[str, Any]:
        return dict(self._metadata[int(expert_id)])

    def set_expert_metadata(self, expert_id: int, **fields: Any) -> None:
        self._metadata[int(expert_id)].update(fields)

    def record_parent_state(self, expert_id: int, state: Mapping[str, Any] | None = None) -> None:
        """Snapshot the weights an expert spawned from (rollback source)."""
        if state is None:
            parent = self._metadata[int(expert_id)].get("parent_expert")
            if parent is None:
                return
            state = self.export_expert_state(int(parent))
        self._parent_state[int(expert_id)] = {
            name: tensor.detach().cpu().clone() for name, tensor in state.items()
        }

    def parent_state(self, expert_id: int) -> dict[str, Any] | None:
        state = self._parent_state.get(int(expert_id))
        return None if state is None else {k: v.clone() for k, v in state.items()}

    # -- state export / hot-swap -------------------------------------------
    def _expert_named_parameters(self):
        for name, param in self.named_parameters():
            if name.startswith("blocks."):
                yield name, param

    def export_expert_state(self, expert_id: int) -> dict[str, Any]:
        torch = _torch()
        index = int(expert_id)
        with torch.no_grad():
            out: dict[str, Any] = {}
            for block_index, block in enumerate(self.blocks):
                for name, tensor in block.export_expert(index).items():
                    out[f"blocks.{block_index}.{name}"] = tensor
            return out

    def _hotswap_index_(self, index: int, state_dict: Mapping[str, Any]) -> None:
        torch = _torch()
        named: dict[str, tuple[Any, int]] = {}
        for block_index, block in enumerate(self.blocks):
            for name, (param, location) in block.logical_locations(int(index)).items():
                named[f"blocks.{block_index}.{name}"] = (param, int(location))
        normalised: dict[str, Any] = {}
        for raw_key, value in state_dict.items():
            key = str(raw_key)
            for prefix in ("moe.", "lora."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
            normalised.setdefault(key, value)
        missing = sorted(set(named) - set(normalised))
        unknown = sorted(set(normalised) - set(named))
        if missing or unknown:
            raise ValueError(
                "expert state does not match the resident stack: "
                f"missing {missing[:5]}, unknown {unknown[:5]}"
            )
        prepared = []
        for name, (param, location) in named.items():
            value = normalised[name]
            tensor = value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            if tuple(tensor.shape) != tuple(param.shape[1:]):
                raise ValueError(
                    f"expert tensor {name!r}: shape {tuple(tensor.shape)} != "
                    f"per-expert shape {tuple(param.shape[1:])}"
                )
            prepared.append(
                (param, location, tensor.to(dtype=param.dtype, device=param.device))
            )
        with torch.no_grad():
            for param, location, tensor in prepared:
                param.data[location].copy_(tensor)

    def hotswap_expert_(self, expert_id: int, state_dict: Mapping[str, Any]) -> "ExpertStack":
        """Copy one expert's values in place (all-or-nothing, data_ptr stable)."""
        self._hotswap_index_(int(expert_id), state_dict)
        return self

    def hotswap_slot_(self, slot: int, state_dict: Mapping[str, Any]) -> "ExpertStack":
        """Copy one expert's values into a physical slot in place."""
        self._hotswap_index_(int(slot), state_dict)
        return self

    def export_router_state(self) -> dict[str, Any]:
        torch = _torch()
        with torch.no_grad():
            return {
                f"router.{name}": param.detach().clone()
                for name, param in self.router.named_parameters()
            }

    def hotswap_router_(self, state_dict: Mapping[str, Any]) -> None:
        self._set_dispatch_hint()
        torch = _torch()
        named = {
            f"router.{name}": p for name, p in self.router.named_parameters()
        }
        optional_named: dict[str, Any] = {}
        if getattr(self.router, "is_proto", False):
            for name in (
                "proto_centroids",
                "proto_counts",
                "proto_filled",
                "proto_locked",
                "proto_probation",
            ):
                named[f"router.{name}"] = getattr(self.router, name)
            if hasattr(self.router, "proto_mean"):
                optional_named["router.proto_mean"] = getattr(self.router, "proto_mean")
        normalised = {}
        for raw_key, value in state_dict.items():
            key = str(raw_key)
            if key.startswith("moe."):
                key = key[len("moe."):]
            normalised.setdefault(key, value)
        allowed = set(named) | set(optional_named)
        missing = sorted(set(named) - set(normalised))
        unknown = sorted(set(normalised) - allowed)
        if missing or unknown:
            raise ValueError(
                f"router state mismatch: missing {missing[:5]}, unknown {unknown[:5]}"
            )
        prepared = []
        for name, param in named.items():
            tensor = normalised[name]
            tensor = tensor.detach() if isinstance(tensor, torch.Tensor) else torch.as_tensor(tensor)
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(f"router tensor {name!r}: shape mismatch")
            prepared.append((param, tensor.to(dtype=param.dtype, device=param.device)))
        for name, param in optional_named.items():
            if name not in normalised:
                continue
            tensor = normalised[name]
            tensor = tensor.detach() if isinstance(tensor, torch.Tensor) else torch.as_tensor(tensor)
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(f"router tensor {name!r}: shape mismatch")
            prepared.append((param, tensor.to(dtype=param.dtype, device=param.device)))
        with torch.no_grad():
            for param, tensor in prepared:
                param.data.copy_(tensor)
            for name, param in optional_named.items():
                if name not in normalised:
                    param.data.zero_()

    # -- in-place serving / reload contract --------------------------------
    @staticmethod
    def _inplace_buffer_copy_(
        buffer, value, name: str, *, strict_device: bool = True
    ) -> None:
        """Copy ``value`` into ``buffer`` in place with strict validation.

        Shape and dtype must match exactly (no silent casts); the device must
        match unless the caller is restoring a portable package.  The buffer's
        ``data_ptr`` is asserted unchanged: reload never reallocates a serving
        tensor.
        """
        torch = _torch()
        tensor = value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        if tuple(tensor.shape) != tuple(buffer.shape):
            raise ValueError(
                f"{name}: shape {tuple(tensor.shape)} != expected {tuple(buffer.shape)}"
            )
        if tensor.dtype != buffer.dtype:
            raise ValueError(
                f"{name}: dtype {tensor.dtype} != expected {buffer.dtype}"
            )
        if strict_device and tensor.device != buffer.device:
            raise ValueError(
                f"{name}: device {tensor.device} != expected {buffer.device}"
            )
        tensor = tensor.to(device=buffer.device)
        pointer = int(buffer.data_ptr())
        with torch.no_grad():
            buffer.copy_(tensor)
        if int(buffer.data_ptr()) != pointer:
            raise RuntimeError(f"{name}: in-place restore changed data_ptr")

    def restore_active_mask_(
        self, values, *, deactivate_missing: bool = False,
        strict_device: bool = True,
    ) -> dict[str, Any]:
        """Restore ``active_mask`` (stack + router) in place.

        With ``deactivate_missing`` every expert whose restored flag is 0 is
        explicitly deactivated (metadata status becomes ``inactive``) instead
        of leaving a stale active expert behind after loading a package.
        """
        self._set_dispatch_hint()
        torch = _torch()
        tensor = values.detach() if isinstance(values, torch.Tensor) else torch.as_tensor(values)
        tensor = tensor.reshape(-1)
        if int(tensor.numel()) != int(self.n_experts):
            raise ValueError(
                f"active_mask: {int(tensor.numel())} entries != {self.n_experts}"
            )
        # Validate the RAW dtype/device before any conversion: a float64 or
        # int64 mask must be rejected, not silently cast into the buffer.
        allowed = (self.active_mask.dtype, self.router.active_mask.dtype)
        if tensor.dtype not in allowed:
            raise ValueError(
                f"active_mask: dtype {tensor.dtype} not in {allowed}"
            )
        if strict_device:
            for name, buffer in (
                ("active_mask", self.active_mask),
                ("router.active_mask", self.router.active_mask),
            ):
                if tensor.device != buffer.device:
                    raise ValueError(
                        f"active_mask: device {tensor.device} != {name} "
                        f"device {buffer.device}"
                    )
        float_values = tensor.to(
            dtype=self.active_mask.dtype, device=self.active_mask.device
        )
        bool_values = tensor.to(
            dtype=torch.bool, device=self.router.active_mask.device
        )
        if deactivate_missing and bool_values.numel() and not bool(bool_values[0]):
            raise ValueError("active_mask cannot deactivate the shared expert 0")
        before = [float(v) for v in self.active_mask.detach().cpu().tolist()]
        self._inplace_buffer_copy_(
            self.active_mask, float_values, "active_mask", strict_device=strict_device
        )
        self._inplace_buffer_copy_(
            self.router.active_mask, bool_values, "router.active_mask",
            strict_device=strict_device,
        )
        if deactivate_missing:
            for expert in range(self.n_experts):
                if expert == 0 or bool(bool_values[expert]):
                    continue
                if self._metadata[expert].get("status") in (
                    "active", "spawned", "deferred", "promoted",
                ):
                    self._metadata[expert]["status"] = "inactive"
        return {
            "before": before,
            "after": [float(v) for v in self.active_mask.detach().cpu().tolist()],
            "deactivated": [
                expert for expert in range(1, self.n_experts)
                if before[expert] > 0.0 and not bool(bool_values[expert])
            ],
        }

    def restore_proto_state_(
        self, state: Mapping[str, Any], *, strict_device: bool = True
    ) -> list[str]:
        """Restore every ``proto_*`` router buffer in place (data_ptr stable)."""
        self._set_dispatch_hint()
        if not getattr(self.router, "is_proto", False):
            if state:
                raise ValueError("proto state given but the router is not proto")
            return []
        torch = _torch()
        names = (
            "proto_centroids", "proto_counts", "proto_filled",
            "proto_locked", "proto_probation",
        )
        optional_names = ("proto_mean",)
        normalised: dict[str, Any] = {}
        for raw_key, value in state.items():
            key = str(raw_key)
            for prefix in ("moe.", "router."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            normalised.setdefault(key, value)
        unknown = sorted(set(normalised) - set(names) - set(optional_names))
        if unknown:
            raise ValueError(f"unknown proto buffers {unknown}")
        restored: list[str] = []
        for name in names:
            if name not in normalised:
                continue
            self._inplace_buffer_copy_(
                getattr(self.router, name), normalised[name], name,
                strict_device=strict_device,
            )
            restored.append(name)
        for name in optional_names:
            buffer = getattr(self.router, name, None)
            if buffer is None:
                continue
            if name in normalised:
                self._inplace_buffer_copy_(
                    buffer, normalised[name], name,
                    strict_device=strict_device,
                )
                restored.append(name)
            else:
                pointer = int(buffer.data_ptr())
                with torch.no_grad():
                    buffer.zero_()
                if int(buffer.data_ptr()) != pointer:
                    raise RuntimeError(f"{name}: in-place zero changed data_ptr")
        return restored

    # -- routing inputs -----------------------------------------------------
    def _set_dispatch_hint(self, experts: Sequence[int] | None = None) -> None:
        self._hinted_proto_idx = None
        if self._slots is not None:
            experts = None  # SlotManager remaps logical IDs before gathering.
        if isinstance(self.blocks[0], _MixedRankBlockExperts):
            for block in self.blocks:
                block.set_active_experts(experts)

    def prepare_batch(self, num_docs: int) -> None:
        """Pre-allocate the label buffer for a fixed document batch size."""
        self._set_dispatch_hint()
        torch = _torch()
        if self._labels is None or int(self._labels.numel()) != int(num_docs):
            self._labels = torch.full(
                (int(num_docs),), -1, dtype=torch.long, device=self.active_mask.device
            )

    def set_labels(self, labels) -> None:
        if labels is None:
            self._set_dispatch_hint()
            self._labels = None
            return
        # Phase 3.5 supplies labels after proto_assign. Proto ignores them,
        # and a non-proto scalar policy takes precedence over batch labels.
        if not self.router.is_proto and self._label_policy is None:
            self._set_dispatch_hint()
        torch = _torch()
        tensor = torch.as_tensor(labels, dtype=torch.long, device=self.active_mask.device).reshape(-1)
        if self._labels is not None and int(self._labels.numel()) == int(tensor.numel()):
            self._labels.copy_(tensor)
        else:
            # Eager fallback for a new batch size; a compiled run pre-allocates
            # with prepare_batch so the object never changes.
            self._labels = tensor.clone()

    def set_label_policy(self, expert_id: int) -> None:
        """Force every document to one expert during eval (``-1`` = free).

        The policy is a scalar applied to the whole forward, so an oracle eval
        of one eval set never needs a per-document label tensor.
        """
        expert = int(expert_id)
        if expert >= self.n_experts:
            raise IndexError(f"expert {expert_id} outside [0, {self.n_experts})")
        self._label_policy = None if expert < 0 else expert
        if self._label_policy is None:
            # Free eval must not inherit the previous supervised batch.
            self._labels = None
        # Proto bypasses labels. Top-k > 1 includes zero-weight rows that
        # are still gathered even when the first choice is forced.
        pinned = expert >= 0 and not self.router.is_proto and self.router.config.top_k == 1
        self._set_dispatch_hint([expert] if pinned else None)

    def set_step(self, step: int) -> None:
        with _torch().no_grad():
            self._step.fill_(float(step))

    def set_routing_mode(self, mode: str) -> None:
        self._set_dispatch_hint()
        if mode not in router_mod.ROUTER_MODES:
            raise ValueError(f"unknown routing mode {mode!r}")
        self.router.config = router_mod.RouterConfig(
            **{**self.router.config.__dict__, "mode": mode}
        )

    # -- proto routing (frozen-base keys, host-side bank) -------------------
    def _window_digest(self, row, layer: int) -> bytes:
        raw = (
            row.detach()
            .to(device="cpu", dtype=_torch().uint8)
            .contiguous()
            .numpy()
            .tobytes()
        )
        digest = hashlib.blake2b(digest_size=16)
        digest.update(int(layer).to_bytes(4, "little", signed=False))
        digest.update(raw)
        return digest.digest()

    def _window_digests(self, rows, layer: int, raw_inputs=None) -> list[bytes]:
        if raw_inputs is None:
            cpu = rows.detach().to(device="cpu", dtype=_torch().uint8).contiguous().numpy()
        else:
            import numpy as np

            cpu = np.asarray(raw_inputs)
            expected_shape = (int(rows.shape[0]), int(rows.shape[1]))
            if cpu.dtype != np.uint8:
                raise TypeError(f"raw_inputs must have dtype uint8, got {cpu.dtype}")
            if cpu.ndim != 2 or tuple(cpu.shape) != expected_shape:
                raise ValueError(
                    f"raw_inputs must have shape {expected_shape}, got {tuple(cpu.shape)}"
                )
        prefix = int(layer).to_bytes(4, "little", signed=False)
        out: list[bytes] = []
        for index in range(int(cpu.shape[0])):
            digest = hashlib.blake2b(digest_size=16)
            digest.update(prefix)
            digest.update(cpu[index].tobytes())
            out.append(digest.digest())
        return out

    def frozen_split(
        self, model, ids, layer: int, *, lower_trunk=None, lower_trunk_fp16: bool = False,
        prefix_len: int | None = None,
    ):
        """Return (keys, residual) only for a reusable frozen ArmModel prefix."""
        from tmt3.core.pretrained import forward_lower_trunk

        torch = _torch()
        if (
            type(model) is not pretrain.ArmModel
            or self._attached_model_id != id(model)
            or not self.router.is_proto
            or not self._adapters_enabled
            or self._slots is not None
            or layer <= 0 or layer != self.split_layer
            or any(kind != "window" for kind in model.kinds[:layer])
            or torch.nn.modules.module._global_forward_hooks
            or torch.nn.modules.module._global_forward_pre_hooks
            or model._forward_hooks or model._forward_pre_hooks
            or "forward" in vars(model)
        ):
            return None

        # Recheck each microbatch so a late unfreeze or hook takes effect.
        def prefix():
            yield model.frontend
            for i in range(layer):
                yield model.norms[i]
                yield model.blocks[i]
                # _BlockHolder registers parameters, not the projection modules.
                yield model.blocks[i].block.qkv
                yield model.blocks[i].block.o
                yield model.mlp_norms[i]
                yield model.mlps[i]

        for root in prefix():
            if any(m._forward_hooks or m._forward_pre_hooks for m in root.modules()):
                return None
            if any(p.requires_grad or p.dtype != torch.float32 for p in root.parameters()):
                return None

        # ArmModel's window blocks have no dropout or train/eval state.
        # Match extract_keys even inside an enclosing AMP context (#77).
        if lower_trunk_fp16 and lower_trunk is None:
            raise ValueError("lower_trunk_fp16 requires a compiled lower trunk")
        with torch.no_grad(), torch.autocast(
            device_type=ids.device.type, dtype=torch.float16, enabled=lower_trunk_fp16,
        ):
            hidden = (
                forward_lower_trunk(model, ids, layer) if lower_trunk is None
                else lower_trunk(ids)
            )
            # Causal windows let routing reuse the full, fixed-shape residual.
            return pool_prefix_hidden_fp32(hidden, prefix_len), hidden.detach()

    def _early_exit_keys(self, model, ids, layer: int, *, autocast_fp16: bool = False):
        torch = _torch()
        from tmt3.core.pretrained import forward_lower_trunk

        n_blocks = min(int(layer), len(model.blocks))
        with torch.autocast(
            device_type=ids.device.type,
            dtype=torch.float16,
            enabled=bool(autocast_fp16),
        ):
            x = forward_lower_trunk(model, ids, n_blocks)
            return x.mean(dim=1).detach().to(dtype=torch.float32)

    def _full_hook_keys(self, model, ids, layer: int, *, autocast_fp16: bool = False):
        torch = _torch()
        target = model.norms[layer] if layer < len(model.norms) else model.final_norm
        captured: dict[str, Any] = {}

        def hook(module, inputs):
            captured["hidden"] = inputs[0]

        handle = target.register_forward_pre_hook(hook)
        try:
            with torch.no_grad(), torch.autocast(
                device_type=ids.device.type,
                dtype=torch.float16,
                enabled=bool(autocast_fp16),
            ):
                model(ids)
                return captured["hidden"].mean(dim=1).detach().to(dtype=torch.float32)
        finally:
            handle.remove()

    def _check_early_exit_parity(
        self, model, ids, layer: int, *, autocast_fp16: bool = False
    ) -> float:
        """Check parity once per model, layer, input shape, and precision."""
        current = (
            self._early_exit_parity_model_ref()
            if self._early_exit_parity_model_ref is not None
            else self._early_exit_parity_model_fallback
        )
        if current is not model:
            self._early_exit_parity.clear()
            self._early_exit_parity_shapes.clear()
            try:
                self._early_exit_parity_model_ref = weakref.ref(model)
                self._early_exit_parity_model_fallback = None
            except TypeError:
                self._early_exit_parity_model_ref = None
                self._early_exit_parity_model_fallback = model
        base_key = (id(model), int(layer))
        shape = tuple(int(d) for d in ids.shape)
        parity_cache = (
            self._early_exit_parity_fp16 if autocast_fp16
            else self._early_exit_parity
        )
        shape_cache = (
            self._early_exit_parity_fp16_shapes if autocast_fp16
            else self._early_exit_parity_shapes
        )
        key = next(
            (
                cached_key for cached_key, cached_shape in shape_cache.items()
                if cached_key[:2] == base_key and cached_shape == shape
            ),
            base_key,
        )
        if key in parity_cache and shape_cache.get(key) == shape:
            return parity_cache[key]
        if key in parity_cache:
            key = (*base_key, shape)
        if autocast_fp16:
            early = self._early_exit_keys(model, ids, layer, autocast_fp16=True)
            full = self._full_hook_keys(model, ids, layer, autocast_fp16=True)
        else:
            early = self._early_exit_keys(model, ids, layer)
            full = self._full_hook_keys(model, ids, layer)
        diff = float((early - full).abs().max().detach().cpu().item())
        if not diff <= 1e-6:
            raise RuntimeError(
                f"extract_keys early-exit parity {diff:.3e} > 1e-6 "
                f"(layer {layer})"
            )
        parity_cache[key] = diff
        shape_cache[key] = shape
        parity_cache.setdefault(base_key, diff)
        shape_cache.setdefault(base_key, shape)
        return diff

    def key_cache_stats(self) -> dict[str, int]:
        return dict(self._key_cache_stats)

    def extract_keys(
        self, model, ids, *, layer: int | None = None, raw_inputs=None,
        autocast_fp16: bool = False, prefix_len: int | None = None,
    ):
        """Pooled frozen-base hidden state at ``proto_layer`` (no adapters).

        Adapter hooks stay attached for the whole run: a scoped
        ``_adapters_enabled`` toggle makes every hook a no-op (and skips
        routing) so the base representation is exactly the frozen model's (it
        never drifts across T1 -> T2 -> T3) with no per-microbatch
        remove/re-register churn.  For the default layer 8 the forward exits
        after layer 7 (the input to ``norms[8]``) after a one-shot parity
        assertion against the full-stack pre-hook.  Keys are cached in RAM by
        blake2b of the window bytes (bounded by ``config.key_cache_max``) and
        shared across training and evaluation (including repeated eval windows).
        """
        torch = _torch()
        layer = int(self.config.proto_layer if layer is None else layer)
        current = (
            self._key_cache_model_ref()
            if self._key_cache_model_ref is not None
            else self._key_cache_model_fallback
        )
        if current is not model:
            self._key_cache.clear()
            self._key_cache_fp16.clear()
            self._early_exit_parity.clear()
            self._early_exit_parity_fp16.clear()
            self._early_exit_parity_shapes.clear()
            self._early_exit_parity_fp16_shapes.clear()
            try:
                self._key_cache_model_ref = weakref.ref(model)
                self._key_cache_model_fallback = None
            except TypeError:
                self._key_cache_model_ref = None
                self._key_cache_model_fallback = model
            self._early_exit_parity_model_ref = self._key_cache_model_ref
            self._early_exit_parity_model_fallback = self._key_cache_model_fallback
            self._key_cache_stats = {
                "rows": 0, "hits": 0, "misses": 0, "unique_computed": 0,
            }
        was_training = bool(model.training)
        model.eval()
        previous_adapters = self._adapters_enabled
        self._adapters_enabled = False
        try:
            with torch.no_grad():
                rows = ids.detach()
                if rows.dim() == 1:
                    rows = rows.unsqueeze(0)
                rows = slice_prefix_ids(rows, prefix_len)
                if raw_inputs is not None and prefix_len is not None:
                    raw_inputs = slice_prefix_ids(raw_inputs, prefix_len)
                row_count = int(rows.shape[0])
                cache_precision = bool(autocast_fp16)
                cache = self._key_cache_fp16 if cache_precision else self._key_cache
                digests = self._window_digests(rows, layer, raw_inputs=raw_inputs)
                missing_unique: list[bytes] = []
                seen: set[bytes] = set()
                for digest in digests:
                    if (layer, digest) not in cache and digest not in seen:
                        seen.add(digest)
                        missing_unique.append(digest)
                first_row: dict[bytes, int] = {}
                for index, digest in enumerate(digests):
                    first_row.setdefault(digest, index)
                fresh: dict[bytes, Any] = {}
                if missing_unique:
                    if autocast_fp16:
                        self._check_early_exit_parity(
                            model, rows, layer, autocast_fp16=True
                        )
                    else:
                        self._check_early_exit_parity(model, rows, layer)
                    # One batched early-exit forward for this call's misses.
                    unique_rows = (
                        rows
                        if len(missing_unique) == row_count
                        else torch.stack(
                            [rows[first_row[digest]] for digest in missing_unique],
                            dim=0,
                        )
                    )
                    computed_gpu = self._early_exit_keys(
                        model, unique_rows, layer, autocast_fp16=autocast_fp16
                    ).to(device=rows.device, dtype=torch.float32)
                    computed_cpu = computed_gpu.detach().to(
                        device="cpu", dtype=torch.float32
                    )
                    fresh = {
                        digest: computed_gpu[position]
                        for position, digest in enumerate(missing_unique)
                    }
                hit_unique = list(dict.fromkeys(
                    digest for digest in digests if digest not in fresh
                ))
                hit_cpu = (
                    torch.stack([cache[(layer, digest)] for digest in hit_unique], dim=0)
                    if hit_unique else None
                )
                if missing_unique and len(missing_unique) == row_count:
                    # Common training path: every row missed and was unique.
                    keys = computed_gpu
                else:
                    cached_device: dict[bytes, Any] = {}
                    if hit_cpu is not None:
                        hit_gpu = hit_cpu.to(device=rows.device, dtype=torch.float32)
                        cached_device = dict(zip(hit_unique, hit_gpu.unbind(0)))
                    out = [
                        fresh[digest] if digest in fresh else cached_device[digest]
                        for digest in digests
                    ]
                    keys = (
                        torch.stack(out, dim=0)
                        if out
                        else torch.zeros((0, 0), dtype=torch.float32, device=rows.device)
                    )
                for position, digest in enumerate(missing_unique):
                    cache[(layer, digest)] = computed_cpu[position].clone()
                while len(cache) > self._key_cache_max:
                    cache.pop(next(iter(cache)))
                missing_set = set(missing_unique)
                self._key_cache_stats["rows"] += row_count
                self._key_cache_stats["hits"] += sum(
                    1 for digest in digests if digest not in missing_set
                )
                self._key_cache_stats["misses"] += sum(
                    1 for digest in digests if digest in missing_set
                )
                self._key_cache_stats["unique_computed"] += len(missing_unique)
                return keys
        finally:
            self._adapters_enabled = previous_adapters
            if was_training:
                model.train()

    def set_proto_mean(self, mean) -> None:
        self._set_dispatch_hint()
        if not getattr(self.router, "is_proto", False):
            raise ValueError("set_proto_mean() requires a proto router")
        self.router.set_proto_mean(mean)

    def proto_assign(
        self, keys, *, update: bool = True,
        stage: Any = None, step: Any = None, source: Any = None,
    ):
        self._set_dispatch_hint()
        idx = self.router.proto_assign(
            keys, update=update, stage=stage, step=step, source=source
        )

        if update and isinstance(self.blocks[0], _MixedRankBlockExperts):
            # Host assignments include replay and any locked winners. Eval
            # may overwrite _proto_idx directly, so leave it unspecialized.
            self._set_dispatch_hint(self.router._last_proto_slots)
            if self.blocks[0]._active_rank_hint is not None:
                self._hinted_proto_idx = self.router._proto_idx
                # The router's detached view aliases idx. Keep the certified
                # tensor private even if the caller edits the returned IDs.
                return idx.clone()
        return idx

    def seed_proto_centroid(
        self, slot: int, key, *, stage: Any = None, step: Any = None,
        source: Any = "spawn_seed",
    ) -> None:
        self._set_dispatch_hint()
        self.router.seed_centroid(
            slot, key, stage=stage, step=step, source=source
        )

    def end_proto_stage(self, stage: Any = None) -> None:
        self._set_dispatch_hint()
        if getattr(self.router, "is_proto", False):
            self.router.end_stage(stage)

    def proto_report(self) -> dict[str, Any]:
        return self.router.proto_report()

    # -- hooks --------------------------------------------------------------
    def _route(self, pooled) -> None:
        if getattr(self.router, "is_proto", False):
            # Proto routing is decided host-side from frozen-base keys; the
            # compiled forward only reads the resulting static index tensor.
            output = self.router.route(pooled)
            # A different batch size uses nearest-centroid fallback. Direct
            # eval overrides also replace the tensor. Identity requires no
            # device read and Dynamo guards the alias on graph reuse.
            if self._hinted_proto_idx is not None and output.top_idx is not self._hinted_proto_idx:
                self._set_dispatch_hint()
        else:
            labels = self._labels
            if self._label_policy is not None:
                labels = _torch().full(
                    (int(pooled.shape[0]),),
                    int(self._label_policy),
                    dtype=_torch().long,
                    device=pooled.device,
                )
            output = self.router.route(pooled, labels=labels, step=self._step)
        self._last_output = output
        self._top_idx = output.top_idx
        self._top_weights = output.top_weights
        self._aux_loss = output.aux_loss
        if self._slots is not None:
            # Slot mode is eager-only: the swap decision is host-side.
            self._last_selected = sorted(
                {int(value) for value in output.top_idx.detach().reshape(-1).tolist()}
            )
            self._slots.prepare(self._last_selected, output)

    def _delta_from(self, x, a, b):
        return gathered_delta(
            x, a, b, self._top_idx, self._top_weights, self.config.scale
        )

    def _delta(self, x, block_index: int, target: str):
        block = self.blocks[block_index]
        a = getattr(block, f"{target}_A")
        b = getattr(block, f"{target}_B")
        return self._delta_from(x, a, b)

    def attach_hooks(self, model) -> None:
        torch = _torch()
        if self._attached_model_id is not None:
            raise RuntimeError("Adapter-MoE hooks are already attached")
        hooks: list[Any] = []

        from tmt3.core.window_attn import AdditiveQKVHook

        def embed_hook(module, inputs, output):
            if not self._adapters_enabled:
                return None
            pooled = output.mean(dim=1) if output.dim() == 3 else output
            self._route(pooled)

        def split_pre_hook(module, inputs):
            if not self._adapters_enabled:
                return None
            hidden = inputs[0]
            pooled = hidden.mean(dim=1) if hidden.dim() == 3 else hidden
            self._route(pooled)

        if self.split_layer > 0:
            hooks.append(
                model.norms[self.split_layer].register_forward_pre_hook(split_pre_hook)
            )
        else:
            hooks.append(model.frontend.embedding.register_forward_hook(embed_hook))

        use_keep_gate = bool(
            self.split_layer > 0
            or self.shared_blocks is not None
            or float(self.config.adapter_dropout) > 0.0
        )

        # Hooks close over their block's LoRA tensors directly instead of a
        # per-block Python int default/argument.  Dynamo value-specializes
        # int defaults (``__kwdefaults__['_index'] == 0``) and recompiled once
        # per block after a graph break; tensors only get metadata guards, so
        # one compiled graph covers all blocks.
        def _shared_linear_delta(x, sa, sb, sscale: float):
            xa = torch.nn.functional.linear(x.to(sa.dtype), sa[0])
            return torch.nn.functional.linear(xa, sb[0]) * float(sscale)

        def delta_hook(a, b, sa=None, sb=None):
            sscale = float(self.shared_scale)

            def hook(module, inputs, output):
                if not self._adapters_enabled:
                    return None
                x = inputs[0]
                delta = gathered_delta(
                    x,
                    a,
                    b,
                    self._top_idx,
                    self._top_weights,
                    self.config.scale,
                )
                if use_keep_gate:
                    delta = delta * self._routed_keep.to(delta.dtype)
                if sa is not None and sb is not None:
                    sd = _shared_linear_delta(x, sa, sb, sscale)
                    delta = delta + sd.to(delta.dtype)
                if delta.dtype != output.dtype:
                    delta = delta.to(output.dtype)
                return output + delta

            return hook

        def qkv_delta_hook(qa, qb, ka, kb, va, vb, sqa=None, sqb=None, ska=None, skb=None, sva=None, svb=None):
            sscale = float(self.shared_scale)

            def hook(module, inputs, output):
                if not self._adapters_enabled:
                    return None
                x = inputs[0]
                d = module.out_features // 3
                parts = []
                for a, b, sa, sb, offset in (
                    (qa, qb, sqa, sqb, 0),
                    (ka, kb, ska, skb, 1),
                    (va, vb, sva, svb, 2),
                ):
                    if a is None:
                        parts.append(None)
                    else:
                        part = gathered_delta(
                            x,
                            a,
                            b,
                            self._top_idx,
                            self._top_weights,
                            self.config.scale,
                        )
                        if use_keep_gate:
                            part = part * self._routed_keep.to(part.dtype)
                        if sa is not None and sb is not None:
                            sd = _shared_linear_delta(x, sa, sb, sscale)
                            part = part + sd.to(part.dtype)
                        parts.append(part)
                delta_dtype = None
                for part in parts:
                    if part is not None:
                        delta_dtype = part.dtype
                        break
                delta = torch.cat(
                    [
                        part
                        if part is not None
                        else torch.zeros_like(
                            output[..., offset * d : (offset + 1) * d],
                            dtype=delta_dtype,
                        )
                        for part, offset in zip(parts, (0, 1, 2))
                    ],
                    dim=-1,
                )
                if delta.dtype != output.dtype:
                    delta = delta.to(output.dtype)
                return output + delta

            return AdditiveQKVHook(
                hook,
                params=(qa, qb, ka, kb, va, vb, sqa, sqb, ska, skb, sva, svb),
                owner=self,
            )

        def mixed_delta_hook(expert_block, target):
            def hook(module, inputs, output):
                if not self._adapters_enabled:
                    return None
                delta = expert_block.delta_for_target(
                    inputs[0], target, self._top_idx, self._top_weights
                )
                if delta.dtype != output.dtype:
                    delta = delta.to(output.dtype)
                return output + delta

            return hook

        def mixed_qkv_hook(expert_block):
            def hook(module, inputs, output):
                if not self._adapters_enabled:
                    return None
                x = inputs[0]
                d = module.out_features // 3
                parts = []
                for target, offset in (("qkv_q", 0), ("qkv_k", 1), ("qkv_v", 2)):
                    if target in expert_block.targets:
                        parts.append(
                            expert_block.delta_for_target(
                                x, target, self._top_idx, self._top_weights
                            )
                        )
                    else:
                        parts.append(None)
                delta_dtype = None
                for part in parts:
                    if part is not None:
                        delta_dtype = part.dtype
                        break
                delta = torch.cat(
                    [
                        part
                        if part is not None
                        else torch.zeros_like(
                            output[..., offset * d : (offset + 1) * d],
                            dtype=delta_dtype,
                        )
                        for part, offset in zip(parts, (0, 1, 2))
                    ],
                    dim=-1,
                )
                if delta.dtype != output.dtype:
                    delta = delta.to(output.dtype)
                return output + delta

            return AdditiveQKVHook(
                hook,
                params=tuple(expert_block.parameters()),
                owner=self,
            )

        targets = set(self.config.targets)
        for offset, index in enumerate(range(self.split_layer, len(model.blocks))):
            holder = model.blocks[index]
            block = holder.block
            mlp = model.mlps[index]
            expert_block = self.blocks[offset]
            shared_block = self.shared_blocks[offset] if self.shared_blocks is not None else None
            if isinstance(expert_block, _MixedRankBlockExperts):
                if any(t in targets for t in ("qkv_q", "qkv_k", "qkv_v")):
                    hooks.append(
                        block.qkv.register_forward_hook(mixed_qkv_hook(expert_block))
                    )
                if "o" in targets:
                    hooks.append(
                        block.o.register_forward_hook(
                            mixed_delta_hook(expert_block, "o")
                        )
                    )
                for name, module in (
                    ("gate", mlp.gate), ("up", mlp.up), ("down", mlp.down)
                ):
                    if name not in targets:
                        continue
                    hooks.append(
                        module.register_forward_hook(
                            mixed_delta_hook(expert_block, name)
                        )
                    )
                continue
            if any(t in targets for t in ("qkv_q", "qkv_k", "qkv_v")):
                pairs = {
                    target: (
                        (
                            getattr(expert_block, f"{target}_A"),
                            getattr(expert_block, f"{target}_B"),
                        )
                        if target in targets
                        else (None, None)
                    )
                    for target in ("qkv_q", "qkv_k", "qkv_v")
                }
                spairs = {
                    target: (
                        (
                            getattr(shared_block, f"{target}_A"),
                            getattr(shared_block, f"{target}_B"),
                        )
                        if (shared_block is not None and target in targets)
                        else (None, None)
                    )
                    for target in ("qkv_q", "qkv_k", "qkv_v")
                }
                qa, qb = pairs["qkv_q"]
                ka, kb = pairs["qkv_k"]
                va, vb = pairs["qkv_v"]
                sqa, sqb = spairs["qkv_q"]
                ska, skb = spairs["qkv_k"]
                sva, svb = spairs["qkv_v"]
                hooks.append(
                    block.qkv.register_forward_hook(
                        qkv_delta_hook(qa, qb, ka, kb, va, vb, sqa, sqb, ska, skb, sva, svb)
                    )
                )
            if "o" in targets:
                hooks.append(
                    block.o.register_forward_hook(
                        delta_hook(
                            getattr(expert_block, "o_A"),
                            getattr(expert_block, "o_B"),
                            getattr(shared_block, "o_A") if shared_block is not None else None,
                            getattr(shared_block, "o_B") if shared_block is not None else None,
                        )
                    )
                )
            for name, module in (("gate", mlp.gate), ("up", mlp.up), ("down", mlp.down)):
                if name not in targets:
                    continue
                hooks.append(
                    module.register_forward_hook(
                        delta_hook(
                            getattr(expert_block, f"{name}_A"),
                            getattr(expert_block, f"{name}_B"),
                            getattr(shared_block, f"{name}_A") if shared_block is not None else None,
                            getattr(shared_block, f"{name}_B") if shared_block is not None else None,
                        )
                    )
                )
        self._hooks = hooks
        self._attached_model_id = id(model)

    def detach_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks = []
        self._attached_model_id = None

    # -- router bookkeeping -------------------------------------------------
    def pop_aux_loss(self):
        torch = _torch()
        aux = self._aux_loss
        self._aux_loss = None
        if aux is None:
            return torch.zeros((), dtype=torch.float32)
        return aux

    def last_router_output(self) -> router_mod.RouterOutput | None:
        return self._last_output

    def last_router_stats(self) -> dict[str, float]:
        """Scalar snapshot of the last routing decision (for logging)."""
        output = self._last_output
        if output is None:
            return {}
        probs = output.probs.detach()
        counts = _torch().bincount(
            output.top_idx[:, 0].detach(), minlength=int(probs.shape[-1])
        ).to(probs.dtype)
        return {
            "assignment_counts": [int(v) for v in counts.tolist()],
            "mean_prob": [float(v) for v in probs.mean(dim=0).tolist()],
            "dropped_fraction": float(output.dropped_fraction.detach()),
            "warmup_lambda": float(output.warmup_lambda.detach()),
            "capacity": output.capacity,
        }

    # -- optimizer isolation -------------------------------------------------
    def selected_experts(self) -> list[int]:
        """Experts used by the last routing decision (host-side read)."""
        if self._slots is not None:
            return list(self._last_selected)
        if self._top_idx is None:
            return []
        return sorted(
            {int(value) for value in self._top_idx.detach().reshape(-1).tolist()}
        )

    def zero_locked_grads(self, locked) -> int:
        """Zero ``.grad`` rows for every expert id in ``locked`` in place.

        Prevents leaked-document gradients from skewing ``clip_grad_norm_``
        on unlocked experts and complements :meth:`protect_unselected` /
        :meth:`restore_unselected` (which guarantee bit-for-bit AdamW
        immutability across weight decay and primed momentum).
        """
        if not locked:
            return 0
        torch = _torch()
        locked_set = {int(v) for v in locked}
        unlocked = set(range(self.n_experts)) - locked_set
        idx_cache = self._slice_idx_cache
        zeroed = 0
        with torch.no_grad():
            for block in self.blocks:
                for param, keep in block.unselected_slices(unlocked):
                    if param.grad is not None and keep:
                        dev = param.grad.device
                        cache_key = (dev, tuple(keep))
                        idx = idx_cache.get(cache_key)
                        if idx is None or idx.device != dev:
                            if len(idx_cache) >= 512:
                                idx_cache.clear()
                            idx = torch.tensor(keep, dtype=torch.long, device=dev)
                            idx_cache[cache_key] = idx
                        param.grad.index_fill_(0, idx, 0.0)
                        zeroed += len(keep)
        return zeroed

    def protect_unselected(
        self, optimizer=None, *, selected=None, locked=None
    ) -> None:
        """Snapshot unselected (and optionally locked) expert slices (weights + AdamW moments).

        ``selected`` defaults to the last routing decision; a multi-microbatch
        step passes the union over its microbatches.  Any expert id in
        ``locked`` is always protected even if routed to during a step (e.g.
        permanently frozen pretrain experts during Phase 4b CL).  In slot mode
        the protection is by physical slot, not expert id.
        """
        torch = _torch()
        if selected is None:
            if self._slots is not None:
                selected = set(self._slots.last_slots)
            else:
                selected = set(self.selected_experts())
        selected = set(int(v) for v in selected)
        if locked:
            selected -= {int(v) for v in locked}
        idx_cache = self._slice_idx_cache
        buf_cache = self._backup_buf_cache

        def _get_idx(device, keep_tuple: tuple[int, ...]):
            key = (device, keep_tuple)
            idx = idx_cache.get(key)
            if idx is None or idx.device != device:
                if len(idx_cache) >= 512:
                    idx_cache.clear()
                idx = torch.tensor(keep_tuple, dtype=torch.long, device=device)
                idx_cache[key] = idx
            return idx

        def _backup(param_id: int, tensor, idx, n_keep: int, kind: str):
            expected_shape = (n_keep, *tensor.shape[1:])
            key = (param_id, n_keep, kind, tensor.dtype, tensor.device)
            buf = buf_cache.get(key)
            if (
                buf is None
                or buf.shape != expected_shape
                or buf.dtype != tensor.dtype
                or buf.device != tensor.device
            ):
                buf = torch.empty(
                    expected_shape, dtype=tensor.dtype, device=tensor.device
                )
                buf_cache[key] = buf
            torch.index_select(tensor.detach(), 0, idx, out=buf)
            return buf

        backups: list[tuple[Any, tuple[int, ...], Any, Any, Any, Any]] = []
        with torch.no_grad():
            for block in self.blocks:
                for param, keep in block.unselected_slices(selected):
                    if not keep:
                        continue
                    keep_tuple = tuple(keep)
                    n_keep = len(keep_tuple)
                    param_id = id(param)
                    idx_w = _get_idx(param.device, keep_tuple)
                    weight = _backup(param_id, param, idx_w, n_keep, "w")
                    moments = (None, None)
                    if optimizer is not None:
                        state = optimizer.state.get(param)
                        if state:
                            moments = (
                                state.get("exp_avg"),
                                state.get("exp_avg_sq"),
                            )
                    if moments[0] is None:
                        m = None
                    else:
                        idx_m = (
                            idx_w
                            if moments[0].device == param.device
                            else _get_idx(moments[0].device, keep_tuple)
                        )
                        m = _backup(param_id, moments[0], idx_m, n_keep, "m")
                    if moments[1] is None:
                        v = None
                    else:
                        idx_v = (
                            idx_w
                            if moments[1].device == param.device
                            else _get_idx(moments[1].device, keep_tuple)
                        )
                        v = _backup(param_id, moments[1], idx_v, n_keep, "v")
                    backups.append((param, keep_tuple, idx_w, weight, m, v))
        self._backups = backups

    def restore_unselected(self, optimizer=None) -> None:
        """Restore the snapshots taken by :meth:`protect_unselected`."""
        torch = _torch()
        idx_cache = self._slice_idx_cache

        def _get_idx(device, keep_tuple: tuple[int, ...]):
            key = (device, keep_tuple)
            idx = idx_cache.get(key)
            if idx is None or idx.device != device:
                if len(idx_cache) >= 512:
                    idx_cache.clear()
                idx = torch.tensor(keep_tuple, dtype=torch.long, device=device)
                idx_cache[key] = idx
            return idx

        with torch.no_grad():
            for param, keep_tuple, idx_w, weight, m, v in self._backups:
                if not keep_tuple:
                    continue
                if idx_w.device != param.device:
                    idx_w = _get_idx(param.device, keep_tuple)
                param.detach().index_copy_(0, idx_w, weight)
                if optimizer is not None:
                    state = optimizer.state.get(param)
                    if state is not None:
                        exp_avg = state.get("exp_avg")
                        if exp_avg is not None:
                            idx_m = (
                                idx_w
                                if exp_avg.device == idx_w.device
                                else _get_idx(exp_avg.device, keep_tuple)
                            )
                            if m is not None:
                                exp_avg.index_copy_(0, idx_m, m)
                            else:
                                exp_avg.index_fill_(0, idx_m, 0.0)
                        exp_avg_sq = state.get("exp_avg_sq")
                        if exp_avg_sq is not None:
                            idx_v = (
                                idx_w
                                if exp_avg_sq.device == idx_w.device
                                else _get_idx(exp_avg_sq.device, keep_tuple)
                            )
                            if v is not None:
                                exp_avg_sq.index_copy_(0, idx_v, v)
                            else:
                                exp_avg_sq.index_fill_(0, idx_v, 0.0)
        self._backups = []

    # -- slot hot-swap ------------------------------------------------------
    def enable_slot_mode(self, slots: int) -> "SlotManager":
        if (
            self.blocks
            and isinstance(self.blocks[0], _MixedRankBlockExperts)
            and int(slots) < self.n_experts
        ):
            raise ValueError(
                "slot_count < K is not supported for mixed-rank expert stacks "
                f"(slots={slots}, K={self.n_experts})"
            )
        self._set_dispatch_hint()
        self._slots = SlotManager(self, slots)
        return self._slots

    @property
    def slots(self) -> "SlotManager | None":
        return self._slots


class SlotCapacityError(RuntimeError):
    """A batch routed to more distinct experts than there are physical slots."""


class SlotManager:
    """``S < K`` physical slots over the resident stack (eager-only).

    Host-RAM snapshots keep every expert; before a forward the experts needed
    by this batch are swapped into slots with :meth:`ExpertStack.hotswap_slot_`
    (in place, ``data_ptr`` stable).  The router's expert-space indices are
    remapped to slot space through a pre-allocated ``(K,)`` index tensor whose
    values are updated in place (``copy_``), so no parameter object changes.
    A batch that routes to more distinct experts than slots raises
    :class:`SlotCapacityError` (raise ``--slot-count``).
    """

    def __init__(self, stack: ExpertStack, slots: int) -> None:
        torch = _torch()
        self.stack = stack
        self.slots = int(slots)
        if not 1 <= self.slots <= stack.n_experts:
            raise ValueError(
                f"slots must be in [1, {stack.n_experts}], got {slots}"
            )
        self.host = {
            expert: stack.export_expert_state(expert)
            for expert in range(stack.n_experts)
        }
        self.assignment: list[int | None] = [None] * self.slots
        self.slot_of = torch.full(
            (stack.n_experts,), -1, dtype=torch.long, device=stack.active_mask.device
        )
        self.swaps = 0
        self.last_slots: list[int] = []
        self._pinned: set[int] = set()

    @contextmanager
    def pinned(self, *expert_ids: int):
        """Temporarily protect experts from eviction (serving a slot)."""
        added: list[int] = []
        for expert in expert_ids:
            expert = int(expert)
            if expert not in self._pinned:
                self._pinned.add(expert)
                added.append(expert)
        try:
            yield self
        finally:
            for expert in added:
                self._pinned.discard(expert)

    def snapshot_mapping(self) -> dict[str, Any]:
        """JSON-safe physical-slot mapping for an adapter package."""
        return {
            "slots": int(self.slots),
            "assignment": [
                None if occupant is None else int(occupant)
                for occupant in self.assignment
            ],
            "slot_of": [int(v) for v in self.slot_of.detach().cpu().tolist()],
        }

    def restore_mapping_(self, assignment, slot_of) -> None:
        """Restore the ``assignment``/``slot_of`` mapping in place."""
        values = list(assignment)
        if len(values) != int(self.slots):
            raise ValueError(
                f"slot assignment has {len(values)} entries != {self.slots}"
            )
        for occupant in values:
            if occupant is not None and not 0 <= int(occupant) < self.stack.n_experts:
                raise ValueError(f"slot occupant {occupant!r} outside experts")
        tensor = _torch().as_tensor(
            list(slot_of), dtype=self.slot_of.dtype, device=self.slot_of.device
        )
        if tuple(tensor.shape) != tuple(self.slot_of.shape):
            raise ValueError(
                f"slot_of has {tuple(tensor.shape)} entries != {tuple(self.slot_of.shape)}"
            )
        pointer = int(self.slot_of.data_ptr())
        with _torch().no_grad():
            self.slot_of.copy_(tensor)
        if int(self.slot_of.data_ptr()) != pointer:
            raise RuntimeError("slot mapping restore changed slot_of data_ptr")
        self.assignment = [
            None if occupant is None else int(occupant) for occupant in values
        ]

    def _free_or_evict(self, keep: set[int]) -> int:
        """A free slot, else evict the lowest-slot expert not in ``keep``/pinned."""
        for slot, occupant in enumerate(self.assignment):
            if occupant is None:
                return slot
        for slot, occupant in enumerate(self.assignment):
            if occupant is not None and occupant not in keep and occupant not in self._pinned:
                self.host[occupant] = self.stack.export_expert_state(slot)
                with _torch().no_grad():
                    self.slot_of[occupant] = -1
                self.assignment[slot] = None
                return slot
        raise SlotCapacityError(
            f"batch routes to {len(keep)} distinct experts but only {self.slots} "
            "slots exist (pinned occupants cannot be evicted); raise --slot-count"
        )

    def ensure(self, expert_ids: Sequence[int]) -> dict[int, int]:
        """Make ``expert_ids`` resident; returns ``expert -> slot``."""
        needs = list(dict.fromkeys(int(e) for e in expert_ids))
        keep = set(needs)
        for expert in needs:
            if int(self.slot_of[expert].item()) >= 0:
                continue
            slot = self._free_or_evict(keep)
            self.stack.hotswap_slot_(slot, self.host[expert])
            self.assignment[slot] = expert
            with _torch().no_grad():
                self.slot_of[expert] = slot
            self.swaps += 1
        return {expert: int(self.slot_of[expert].item()) for expert in needs}

    def prepare(self, expert_ids: Sequence[int], output: router_mod.RouterOutput) -> None:
        """Swap the needed experts in and remap the decision to slot space."""
        mapping = self.ensure(expert_ids)
        self.last_slots = sorted(set(mapping.values()))
        output.top_idx = torch_index(self.stack, output.top_idx, mapping)
        self.stack._top_idx = output.top_idx

    def flush(self) -> None:
        """Save every resident slot back to its host snapshot."""
        for slot, expert in enumerate(self.assignment):
            if expert is not None:
                self.host[expert] = self.stack.export_expert_state(slot)


def torch_index(stack, top_idx, mapping: Mapping[int, int]):
    torch = _torch()
    lookup = torch.full(
        (stack.n_experts,), -1, dtype=torch.long, device=top_idx.device
    )
    for expert, slot in mapping.items():
        lookup[int(expert)] = int(slot)
    mapped = lookup[top_idx]
    if bool((mapped < 0).any()):
        raise RuntimeError("slot hot-swap did not cover a routed expert")
    return mapped


def attach_adapter_moe(
    model,
    config: ExpertConfig | None = None,
    *,
    device=None,
    dtype=None,
) -> ExpertStack:
    """Attach a fresh Adapter-MoE stack to ``model`` (base frozen).

    The base parameters keep their names and are frozen; only ``model.moe.*``
    (experts + router) stays trainable.  Initialisation is deterministic from
    ``config.seed``.
    """
    torch = _torch()
    if hasattr(model, "moe"):
        raise ValueError("model already has a 'moe' submodule attached")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int((config or ExpertConfig()).seed))
        stack = ExpertStack(model, config)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:  # pragma: no cover - empty model not expected
            device = None
    if dtype is None:
        try:
            dtype = next(model.parameters()).dtype
        except StopIteration:  # pragma: no cover
            dtype = None
    if device is not None:
        stack.to(device=device)
    # ADR-0005 precision guard: LoRA master weights and the proto centroid
    # bank stay FP32 even when the surrounding model module is non-FP32.
    with torch.no_grad():
        for param in stack.parameters():
            if param.dtype != torch.float32:
                param.data = param.data.float()
        for buffer in stack.buffers():
            if buffer.is_floating_point() and buffer.dtype != torch.float32:
                buffer.data = buffer.data.float()
    for name, param in model.named_parameters():
        if not name.startswith("moe."):
            param.requires_grad_(False)
    stack.attach_hooks(model)
    model.add_module("moe", stack)
    return stack


def moe_parameters(model) -> list[Any]:
    """Every trainable Adapter-MoE parameter of ``model.moe``."""
    stack = getattr(model, "moe", None)
    if stack is None:
        return []
    return [p for p in stack.parameters() if p.requires_grad]


def compute_core_version_hash(model) -> str:
    """Deterministic SHA-256 of the base model weights (excluding moe/lora)."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if name.startswith("moe.") or name.startswith("lora."):
            continue
        digest.update(name.encode("utf-8"))
        arr = param.detach().to(device="cpu", dtype=_torch().float32).contiguous().numpy()
        digest.update(str(arr.shape).encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


__all__ = [
    "ExpertConfig",
    "ExpertStack",
    "SlotManager",
    "attach_adapter_moe",
    "compute_core_version_hash",
    "gathered_delta",
    "moe_parameters",
]
