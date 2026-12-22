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

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from tmt3.cl import lora as lora_mod
from tmt3.moe import router as router_mod
from tmt3.train import pretrain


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
    probation_docs: int = 0
    probation_margin: float = 0.0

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
            probation_docs=int(self.probation_docs),
            probation_margin=float(self.probation_margin),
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


class ExpertStack(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """Resident Adapter-MoE: ``(K, ...)`` experts + pooled-context router."""

    def __init__(self, model, config: ExpertConfig | None = None) -> None:
        super().__init__()
        torch = _torch()
        self.config = config or ExpertConfig()
        self.d_model, self.d_ff = lora_mod._block_shapes(model)
        self.n_experts = int(self.config.allocated_experts)
        self.blocks = torch.nn.ModuleList(
            [
                _BlockExperts(
                    self.d_model,
                    self.d_ff,
                    self.n_experts,
                    self.config.rank,
                    self.config.targets,
                    seed=int(self.config.seed) + index,
                )
                for index in range(len(model.blocks))
            ]
        )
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
        self._labels: Any = None
        self._label_policy: int | None = None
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
        self._backups: list[Any] = []
        self._last_selected: list[int] = [0]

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

    def expert_parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.expert_parameters()))

    def active_expert_parameter_count(self) -> int:
        per_expert = self.expert_parameter_count() // max(1, self.n_experts)
        return per_expert * int(self.active_mask.sum().item())

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def active_expert_count(self) -> int:
        return int(self.active_mask.sum().item())

    # -- expert lifecycle ---------------------------------------------------
    def activate_expert(self, expert_id: int, *, task: str | None = None) -> None:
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
            return {
                name: param.detach()[index].clone()
                for name, param in self._expert_named_parameters()
            }

    def _hotswap_index_(self, index: int, state_dict: Mapping[str, Any]) -> None:
        torch = _torch()
        named = dict(self._expert_named_parameters())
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
        for name, param in named.items():
            value = normalised[name]
            tensor = value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            if tuple(tensor.shape) != tuple(param.shape[1:]):
                raise ValueError(
                    f"expert tensor {name!r}: shape {tuple(tensor.shape)} != "
                    f"per-expert shape {tuple(param.shape[1:])}"
                )
            prepared.append((param, tensor.to(dtype=param.dtype, device=param.device)))
        with torch.no_grad():
            for param, tensor in prepared:
                param.data[int(index)].copy_(tensor)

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
        torch = _torch()
        named = {f"router.{name}": p for name, p in self.router.named_parameters()}
        normalised = {}
        for raw_key, value in state_dict.items():
            key = str(raw_key)
            if key.startswith("moe."):
                key = key[len("moe."):]
            normalised.setdefault(key, value)
        missing = sorted(set(named) - set(normalised))
        unknown = sorted(set(normalised) - set(named))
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
        with torch.no_grad():
            for param, tensor in prepared:
                param.data.copy_(tensor)

    # -- routing inputs -----------------------------------------------------
    def prepare_batch(self, num_docs: int) -> None:
        """Pre-allocate the label buffer for a fixed document batch size."""
        torch = _torch()
        if self._labels is None or int(self._labels.numel()) != int(num_docs):
            self._labels = torch.full(
                (int(num_docs),), -1, dtype=torch.long, device=self.active_mask.device
            )

    def set_labels(self, labels) -> None:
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
        self._label_policy = None if int(expert_id) < 0 else int(expert_id)
        if self._label_policy is not None and not 0 <= self._label_policy < self.n_experts:
            raise IndexError(
                f"expert {expert_id} outside [0, {self.n_experts})"
            )

    def set_step(self, step: int) -> None:
        with _torch().no_grad():
            self._step.fill_(float(step))

    def set_routing_mode(self, mode: str) -> None:
        if mode not in router_mod.ROUTER_MODES:
            raise ValueError(f"unknown routing mode {mode!r}")
        self.router.config = router_mod.RouterConfig(
            **{**self.router.config.__dict__, "mode": mode}
        )

    # -- proto routing (frozen-base keys, host-side bank) -------------------
    def extract_keys(self, model, ids, *, layer: int | None = None):
        """Pooled frozen-base hidden state at ``proto_layer`` (no adapters).

        Temporarily removes every adapter hook so the base representation is
        exactly the frozen model's (it never drifts across T1 -> T2 -> T3),
        captures the residual stream entering ``norms[layer]``, mean-pools it
        and restores the hooks.  Runs eagerly under ``no_grad`` in eval mode.
        """
        torch = _torch()
        layer = int(self.config.proto_layer if layer is None else layer)
        target = model.norms[layer] if layer < len(model.norms) else model.final_norm
        captured: dict[str, Any] = {}

        def hook(module, inputs):
            captured["hidden"] = inputs[0]

        saved = list(self._hooks)
        for handle in saved:
            handle.remove()
        self._hooks = []
        self._attached_model_id = None
        handle = target.register_forward_pre_hook(hook)
        was_training = bool(model.training)
        model.eval()
        try:
            with torch.no_grad():
                model(ids)
        finally:
            handle.remove()
            if was_training:
                model.train()
            self.attach_hooks(model)
        hidden = captured["hidden"]
        return hidden.mean(dim=1).detach()

    def proto_assign(self, keys, *, update: bool = True):
        return self.router.proto_assign(keys, update=update)

    def seed_proto_centroid(self, slot: int, key) -> None:
        self.router.seed_centroid(slot, key)

    def proto_report(self) -> dict[str, Any]:
        return self.router.proto_report()

    # -- hooks --------------------------------------------------------------
    def _route(self, pooled) -> None:
        if getattr(self.router, "is_proto", False):
            # Proto routing is decided host-side from frozen-base keys; the
            # compiled forward only reads the resulting static index tensor.
            output = self.router.route(pooled)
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

        def embed_hook(module, inputs, output):
            pooled = output.mean(dim=1) if output.dim() == 3 else output
            self._route(pooled)

        hooks.append(model.frontend.embedding.register_forward_hook(embed_hook))

        # Hooks close over their block's LoRA tensors directly instead of a
        # per-block Python int default/argument.  Dynamo value-specializes
        # int defaults (``__kwdefaults__['_index'] == 0``) and recompiled once
        # per block after a graph break; tensors only get metadata guards, so
        # one compiled graph covers all blocks.
        def delta_hook(a, b):
            def hook(module, inputs, output):
                delta = gathered_delta(
                    inputs[0],
                    a,
                    b,
                    self._top_idx,
                    self._top_weights,
                    self.config.scale,
                )
                if delta.dtype != output.dtype:
                    delta = delta.to(output.dtype)
                return output + delta

            return hook

        def qkv_delta_hook(qa, qb, ka, kb, va, vb):
            def hook(module, inputs, output):
                x = inputs[0]
                d = module.out_features // 3
                parts = []
                for a, b, offset in ((qa, qb, 0), (ka, kb, 1), (va, vb, 2)):
                    if a is None:
                        parts.append(None)
                    else:
                        parts.append(
                            gathered_delta(
                                x,
                                a,
                                b,
                                self._top_idx,
                                self._top_weights,
                                self.config.scale,
                            )
                        )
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

            return hook

        targets = set(self.config.targets)
        for index in range(len(model.blocks)):
            holder = model.blocks[index]
            block = holder.block
            mlp = model.mlps[index]
            expert_block = self.blocks[index]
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
                qa, qb = pairs["qkv_q"]
                ka, kb = pairs["qkv_k"]
                va, vb = pairs["qkv_v"]
                hooks.append(
                    block.qkv.register_forward_hook(
                        qkv_delta_hook(qa, qb, ka, kb, va, vb)
                    )
                )
            if "o" in targets:
                hooks.append(
                    block.o.register_forward_hook(
                        delta_hook(
                            getattr(expert_block, "o_A"),
                            getattr(expert_block, "o_B"),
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

    def protect_unselected(self, optimizer=None, *, selected=None) -> None:
        """Snapshot unselected expert slices (weights + AdamW moments).

        ``selected`` defaults to the last routing decision; a multi-microbatch
        step passes the union over its microbatches.  In slot mode the
        protection is by physical slot, not expert id.
        """
        torch = _torch()
        if selected is None:
            if self._slots is not None:
                selected = set(self._slots.last_slots)
            else:
                selected = set(self.selected_experts())
        selected = set(int(v) for v in selected)
        backups: list[tuple[Any, list[int], Any, Any, Any]] = []
        for _, param in self._expert_named_parameters():
            keep = [e for e in range(self.n_experts) if e not in selected]
            if not keep:
                continue
            weight = param.detach()[keep].clone()
            moments = (None, None)
            if optimizer is not None:
                state = optimizer.state.get(param)
                if state:
                    moments = (
                        state.get("exp_avg"),
                        state.get("exp_avg_sq"),
                    )
            m = None if moments[0] is None else moments[0].detach()[keep].clone()
            v = None if moments[1] is None else moments[1].detach()[keep].clone()
            backups.append((param, keep, weight, m, v))
        self._backups = backups

    def restore_unselected(self, optimizer=None) -> None:
        """Restore the snapshots taken by :meth:`protect_unselected`."""
        torch = _torch()
        with torch.no_grad():
            for param, keep, weight, m, v in self._backups:
                param.data[keep] = weight
                if optimizer is not None:
                    state = optimizer.state.get(param)
                    if state is not None:
                        if m is not None and state.get("exp_avg") is not None:
                            state["exp_avg"][keep] = m
                        if v is not None and state.get("exp_avg_sq") is not None:
                            state["exp_avg_sq"][keep] = v
        self._backups = []

    # -- slot hot-swap ------------------------------------------------------
    def enable_slot_mode(self, slots: int) -> "SlotManager":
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

    def _free_or_evict(self, keep: set[int]) -> int:
        """A free slot, else evict the lowest-slot expert not in ``keep``."""
        for slot, occupant in enumerate(self.assignment):
            if occupant is None:
                return slot
        for slot, occupant in enumerate(self.assignment):
            if occupant is not None and occupant not in keep:
                self.host[occupant] = self.stack.export_expert_state(slot)
                with _torch().no_grad():
                    self.slot_of[occupant] = -1
                self.assignment[slot] = None
                return slot
        raise SlotCapacityError(
            f"batch routes to {len(keep)} distinct experts but only {self.slots} "
            "slots exist; raise --slot-count"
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
    if device is not None or dtype is not None:
        stack.to(device=device, dtype=dtype)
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


__all__ = [
    "ExpertConfig",
    "ExpertStack",
    "SlotManager",
    "attach_adapter_moe",
    "gathered_delta",
    "moe_parameters",
]
