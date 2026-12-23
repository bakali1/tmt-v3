"""Serving-side adapter merge for the Phase 4b Adapter-MoE.

``merge_adapter_for_serving(model, expert_index)`` folds ONE active LoRA expert
into a SCRATCH COPY of the base weights::

    W_served[target] = W_base[target] + scale_e * (B_e @ A_e)

The frozen base parameter tensors are only ever read (``state_dict`` values are
copied into a freshly constructed ``ArmModel``); the merge mutates the scratch
copy alone.  The served model has no hooks and no gather, so a single-expert
decode does one GEMM per projection instead of the hooked two-GEMM gather.

Mixed-rank arms (``B0_ASYM``) resolve each expert through the block's
``logical_locations(expert)`` - the per-rank group position - and use that
expert's own ``alpha/rank`` scale, never the stack-wide default.

Slot-backed experts are served through their PHYSICAL slot: the ``SlotManager``
is flushed first, the logical expert is made resident, and the slot is pinned
against eviction for the duration of the merge.  ``restore_serving_state``
implements the reload half of the contract (in-place ``proto_*`` / active-mask
restore with ``data_ptr`` assertions).

Reference speed (target hardware, not asserted here): rima single-expert
serving is expected to recover from ~67.5 tok/s with hooks to ~135-146 tok/s
merged.  This CPU environment measures neither number; the tests assert the
numerical contract (parity <= 1e-4 against the unmerged hooked forward).
"""

from __future__ import annotations

from typing import Any, Mapping

from tmt3.train import pretrain


def _torch():
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("serving merge needs torch; set TMT_TORCH_SITE")
    return torch


def infer_pretrain_config(model) -> pretrain.PretrainConfig:
    """Rebuild the ArmModel config from an assembled model (window arm only)."""
    kinds = {getattr(holder, "kind", None) for holder in model.blocks}
    if kinds != {"window"}:
        raise ValueError(
            f"merge_adapter_for_serving supports the window arm only, got {sorted(kinds)}"
        )
    return pretrain.PretrainConfig(
        arm="window",
        d_model=int(model.frontend.embedding.weight.shape[1]),
        n_layers=len(model.blocks),
        d_ff=int(model.mlps[0].gate.weight.shape[0]),
        window=int(model.blocks[0].block.window),
        chunk=int(getattr(model.blocks[0].block, "chunk", 64)),
        vocab=str(getattr(model.frontend, "kind", "byte")),
        seq_len=1024,
        extras={"n_heads": int(model.blocks[0].block.n_heads)},
    )


def _block_scale(block, expert: int, stack) -> float:
    """Per-expert LoRA scale (mixed-rank blocks carry their own table)."""
    logical = getattr(block, "logical_scale", None)
    if callable(logical):
        return float(logical(int(expert)))
    return float(stack.config.scale)


def _resolve_serving_index(stack, expert: int) -> tuple[int, Any]:
    """Map a logical expert to the tensor index actually holding its weights.

    Resident mode uses the logical id directly.  Slot mode flushes the host
    snapshots, makes the expert resident, and returns its physical slot while
    the caller holds the pin.
    """
    slots = getattr(stack, "slots", None)
    if slots is None:
        return int(expert), None
    slots.flush()
    slots.ensure([int(expert)])
    slot = int(slots.slot_of[int(expert)].item())
    if slot < 0 or slots.assignment[slot] != int(expert):
        raise RuntimeError(
            f"slot manager did not make expert {expert} resident (slot {slot})"
        )
    return slot, slots


class MergedServingModel:
    """A hook-free ArmModel whose base weights were copied and merged once."""

    def __init__(self, model, expert_index: int) -> None:
        torch = _torch()
        stack = getattr(model, "moe", None)
        if stack is None:
            raise ValueError("model has no 'moe' adapter stack to merge")
        if not 0 <= int(expert_index) < stack.n_experts:
            raise IndexError(f"expert {expert_index} outside [0, {stack.n_experts})")
        if float(stack.active_mask[int(expert_index)].item()) == 0.0:
            raise ValueError(f"expert {expert_index} is not active")
        self.expert_index = int(expert_index)
        self.config = infer_pretrain_config(model)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            scratch = pretrain.ArmModel(self.config)
        # The seeded init above stays on CPU (device-independent values), then
        # the scratch copy follows the source model so folding CUDA adapter
        # deltas never mixes devices.
        reference = next(model.parameters())
        scratch = scratch.to(device=reference.device, dtype=reference.dtype)
        base_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if not key.startswith("moe.")
        }
        scratch.load_state_dict(base_state, strict=False)
        scratch.eval()
        self.model = scratch
        self.scale = _block_scale(stack.blocks[0], self.expert_index, stack)
        self.served_slot: int | None = None
        self._fold(stack)

    def _fold(self, stack) -> None:
        torch = _torch()
        expert = self.expert_index
        index, slots = _resolve_serving_index(stack, expert)
        context = slots.pinned(expert) if slots is not None else _null_context()
        with context:
            if slots is not None:
                self.served_slot = int(index)
            with torch.no_grad():
                for block_index in range(len(self.model.blocks)):
                    holder = self.model.blocks[block_index]
                    block = holder.block
                    mlp = self.model.mlps[block_index]
                    params = stack.blocks[block_index]
                    scale = _block_scale(params, expert, stack)
                    locations = params.logical_locations(int(index))
                    d = int(block.qkv.out_features) // 3
                    for offset, target in ((0, "qkv_q"), (1, "qkv_k"), (2, "qkv_v")):
                        a_param, a_index = locations[f"{target}_A"]
                        b_param, b_index = locations[f"{target}_B"]
                        delta = (b_param[b_index] @ a_param[a_index]) * scale
                        block.qkv.weight.data[offset * d : (offset + 1) * d] += delta
                    for target, module in (
                        ("o", block.o),
                        ("gate", mlp.gate),
                        ("up", mlp.up),
                        ("down", mlp.down),
                    ):
                        a_param, a_index = locations[f"{target}_A"]
                        b_param, b_index = locations[f"{target}_B"]
                        module.weight.data += (
                            b_param[b_index] @ a_param[a_index]
                        ) * scale

    def forward(self, ids):
        return self.model(ids)

    __call__ = forward


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *exc) -> bool:
        return False


def merge_adapter_for_serving(model, expert_index: int) -> MergedServingModel:
    """Fold one active expert into a scratch copy of the base (see module doc)."""
    return MergedServingModel(model, expert_index)


def restore_serving_state(
    stack,
    *,
    active_mask=None,
    proto_state: Mapping[str, Any] | None = None,
    slot_state: Mapping[str, Any] | None = None,
    strict_device: bool = True,
) -> dict[str, Any]:
    """Reload a serving stack from portable state without reallocating tensors.

    Quiesces ``SlotManager`` first (``flush``), then restores ``proto_*``
    buffers and ``active_mask`` via in-place ``copy_`` with strict
    shape/dtype/device validation.  Every restored tensor keeps its
    ``data_ptr``.  A package ``assignment``/``slot_of`` mapping is validated and
    copied into the slot index tensor in place.
    """
    torch = _torch()
    report: dict[str, Any] = {}
    slots = getattr(stack, "slots", None)
    if slots is not None:
        slots.flush()
        report["slots_flushed"] = True
    if proto_state:
        report["proto_restored"] = stack.restore_proto_state_(
            proto_state, strict_device=strict_device
        )
    if active_mask is not None:
        report["active_mask"] = stack.restore_active_mask_(
            active_mask, deactivate_missing=True, strict_device=strict_device
        )
    if slot_state and slots is not None:
        if int(slot_state.get("slots", slots.slots)) != int(slots.slots):
            raise ValueError(
                f"package slot count {slot_state.get('slots')} != stack {slots.slots}"
            )
        slots.restore_mapping_(
            slot_state.get("assignment") or [None] * slots.slots,
            slot_state.get("slot_of") or [-1] * stack.n_experts,
        )
        report["slot_mapping_restored"] = True
        report["slot_of_data_ptr"] = int(slots.slot_of.data_ptr())
    return report


__all__ = [
    "MergedServingModel",
    "infer_pretrain_config",
    "merge_adapter_for_serving",
    "restore_serving_state",
]
