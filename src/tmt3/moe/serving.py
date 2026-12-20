"""Serving-side adapter merge for the Phase 4b Adapter-MoE.

``merge_adapter_for_serving(model, expert_index)`` folds ONE active LoRA expert
into a SCRATCH COPY of the base weights::

    W_served[target] = W_base[target] + scale * (B_e @ A_e)

The frozen base parameter tensors are only ever read (``state_dict`` values are
copied into a freshly constructed ``ArmModel``); the merge mutates the scratch
copy alone.  The served model has no hooks and no gather, so a single-expert
decode does one GEMM per projection instead of the hooked two-GEMM gather.

Reference speed (target hardware, not asserted here): rima single-expert
serving is expected to recover from ~67.5 tok/s with hooks to ~135-146 tok/s
merged.  This CPU environment measures neither number; the tests assert the
numerical contract (parity <= 1e-4 against the unmerged hooked forward).
"""

from __future__ import annotations

from typing import Any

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
        self.scale = float(stack.config.scale)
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
        self._fold(stack)

    def _fold(self, stack) -> None:
        torch = _torch()
        index = self.expert_index
        with torch.no_grad():
            for block_index in range(len(self.model.blocks)):
                holder = self.model.blocks[block_index]
                block = holder.block
                mlp = self.model.mlps[block_index]
                params = stack.blocks[block_index]
                d = int(block.qkv.out_features) // 3
                for offset, target in ((0, "qkv_q"), (1, "qkv_k"), (2, "qkv_v")):
                    a = getattr(params, f"{target}_A")[index]
                    b = getattr(params, f"{target}_B")[index]
                    delta = (b @ a) * self.scale
                    block.qkv.weight.data[offset * d : (offset + 1) * d] += delta
                for target, module in (
                    ("o", block.o),
                    ("gate", mlp.gate),
                    ("up", mlp.up),
                    ("down", mlp.down),
                ):
                    a = getattr(params, f"{target}_A")[index]
                    b = getattr(params, f"{target}_B")[index]
                    module.weight.data += (b @ a) * self.scale

    def forward(self, ids):
        return self.model(ids)

    __call__ = forward


def merge_adapter_for_serving(model, expert_index: int) -> MergedServingModel:
    """Fold one active expert into a scratch copy of the base (see module doc)."""
    return MergedServingModel(model, expert_index)


__all__ = ["MergedServingModel", "infer_pretrain_config", "merge_adapter_for_serving"]
