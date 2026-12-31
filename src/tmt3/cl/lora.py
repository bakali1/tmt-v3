"""Rank-16 LoRA adapters for the Phase 4a A3 arm.

Targets (7 projections per layer, preserving every base parameter name)
----------------------------------------------------------------------
``qkv`` (split into q, k, v output slices), ``o``, ``gate``, ``up``, ``down``.
At the locked substrate (``d_model=640``, ``d_ff=1280``, 12 layers) this is
``174,080`` parameters per layer = ``2,088,960`` total.

Implementation
--------------
The base ``ArmModel`` keeps its original modules and parameter names
(``blocks.N.p0..p3``, ``mlps.N.gate.weight``, ...).  Adapters live in a
separate submodule ``model.lora`` with fixed-shape ``A``/``B`` parameters and
a forward hook on each base ``nn.Linear``:

    y = base(x) + scale * ((x @ A^T) @ B^T),   scale = alpha / r

``A`` is initialised uniformly in ``[-1/sqrt(fan_in), 1/sqrt(fan_in)]`` and
``B`` at zero, so a freshly attached adapter is an exact no-op.  The hook body
is pure tensor arithmetic with no data-dependent Python control flow, so it
is compatible with ``torch.compile``.

Hot-swap contract
-----------------
``export_adapter_state()`` returns cloned tensors keyed by the adapter
parameter names (relative to ``model.lora``).  ``hotswap_(state_dict)``
copies values with ``param.data.copy_()`` into the existing preallocated
parameters: no parameter is replaced, reallocated, or re-dtyped and the
parameter set is unchanged (pointer ids / ``data_ptr`` stay constant).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from tmt3.train import pretrain

#: identities of the seven LoRA targets per layer (qkv is fused in the base)
LORA_TARGETS = ("qkv_q", "qkv_k", "qkv_v", "o", "gate", "up", "down")


@dataclass(frozen=True)
class LoRAConfig:
    """LoRA geometry: rank 16, alpha 32 (scale 2.0), all seven projections."""

    rank: int = 16
    alpha: float = 32.0
    targets: tuple[str, ...] = LORA_TARGETS

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"rank must be a positive int, got {self.rank!r}")
        if not (float(self.alpha) > 0):
            raise ValueError(f"alpha must be positive, got {self.alpha!r}")
        unknown = sorted(set(self.targets) - set(LORA_TARGETS))
        if unknown:
            raise ValueError(
                f"unknown LoRA targets {unknown}; expected a subset of {LORA_TARGETS}"
            )
        if not self.targets:
            raise ValueError("LoRA targets must not be empty")

    @property
    def scale(self) -> float:
        return float(self.alpha) / float(self.rank)


def _shapes(d_model: int, d_ff: int, rank: int) -> dict[str, tuple[int, int]]:
    """``(A_shape, B_shape)`` flattened into the parameter-shape table."""
    d = int(d_model)
    f = int(d_ff)
    r = int(rank)
    spec = {
        "qkv_q": (d, d),
        "qkv_k": (d, d),
        "qkv_v": (d, d),
        "o": (d, d),
        "gate": (d, f),
        "up": (d, f),
        "down": (f, d),
    }
    shapes: dict[str, tuple[int, int]] = {}
    for name, (fan_in, fan_out) in spec.items():
        shapes[f"{name}_A"] = (r, fan_in)
        shapes[f"{name}_B"] = (fan_out, r)
    return shapes


def _block_shapes(model) -> tuple[int, int]:
    """``(d_model, d_ff)`` inferred from the assembled ArmModel."""
    d_model = int(model.frontend.embedding.weight.shape[1])
    d_ff = int(model.mlps[0].gate.weight.shape[0])
    return d_model, d_ff


class _BlockLoRA(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """The adapter parameters of one block (all seven projections)."""

    def __init__(self, d_model: int, d_ff: int, rank: int, targets) -> None:
        super().__init__()
        torch = pretrain.torch
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.rank = int(rank)
        self.targets = tuple(targets)
        shapes = _shapes(d_model, d_ff, rank)
        for target in LORA_TARGETS:
            if target not in self.targets:
                continue
            a_shape = shapes[f"{target}_A"]
            b_shape = shapes[f"{target}_B"]
            self.register_parameter(
                f"{target}_A",
                torch.nn.Parameter(torch.empty(a_shape, dtype=torch.float32)),
            )
            self.register_parameter(
                f"{target}_B",
                torch.nn.Parameter(torch.zeros(b_shape, dtype=torch.float32)),
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch = pretrain.torch
        with torch.no_grad():
            for target in self.targets:
                a = getattr(self, f"{target}_A")
                b = getattr(self, f"{target}_B")
                fan_in = int(a.shape[1])
                bound = 1.0 / math.sqrt(float(fan_in))
                a.uniform_(-bound, bound)
                b.zero_()


class LoRAAdapters(pretrain.torch.nn.Module if pretrain.torch is not None else object):
    """Adapter parameter collection attached to ``model.lora``."""

    def __init__(self, model, config: LoRAConfig | None = None) -> None:
        super().__init__()
        torch = pretrain.torch
        if torch is None:
            raise RuntimeError(
                "LoRA adapters need torch; install it or point TMT_TORCH_SITE "
                "at the offline CPU build"
            )
        self.config = config or LoRAConfig()
        self.d_model, self.d_ff = _block_shapes(model)
        self.blocks = torch.nn.ModuleList(
            [
                _BlockLoRA(self.d_model, self.d_ff, self.config.rank, self.config.targets)
                for _ in range(len(model.blocks))
            ]
        )
        self._hooks: list[Any] = []
        self._attached_model_id: int | None = None

    # -- state export / hot-swap ------------------------------------------
    def parameter_names(self) -> list[str]:
        return [name for name, _ in self.named_parameters()]

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def export_adapter_state(self) -> dict[str, Any]:
        """Clone every adapter tensor, keyed by its ``model.lora`` relative name."""
        torch = pretrain.torch
        with torch.no_grad():
            return {
                name: param.detach().clone()
                for name, param in self.named_parameters()
            }

    def hotswap_(self, state_dict: Mapping[str, Any]) -> "LoRAAdapters":
        """Copy adapter values in place into the preallocated parameters.

        Keys may be given relative to ``model.lora`` (``blocks.0.o_A``) or with
        the ``lora.`` prefix.  The key set and every shape must match exactly.
        ``param.data.copy_()`` is used so parameter identity, shape, storage
        and dtype never change.
        """
        torch = pretrain.torch
        normalised: dict[str, Any] = {}
        for raw_key, value in state_dict.items():
            key = str(raw_key)
            if key.startswith("lora."):
                key = key[len("lora.") :]
            if key not in normalised:
                normalised[key] = value
        named = dict(self.named_parameters())
        missing = sorted(set(named) - set(normalised))
        unknown = sorted(set(normalised) - set(named))
        if missing or unknown:
            raise ValueError(
                "adapter state does not match the attached LoRA parameter set: "
                f"missing {missing[:5]}, unknown {unknown[:5]}"
            )
        # Validate everything before mutating anything (all-or-nothing swap).
        prepared: list[tuple[Any, Any]] = []
        for name, param in named.items():
            value = normalised[name]
            if isinstance(value, torch.Tensor):
                tensor = value.detach()
            else:
                tensor = torch.as_tensor(value)
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"adapter tensor {name!r}: shape {tuple(tensor.shape)} != "
                    f"parameter shape {tuple(param.shape)}"
                )
            prepared.append((param, tensor))
        with torch.no_grad():
            for param, tensor in prepared:
                param.data.copy_(tensor)
        return self

    # -- hook lifecycle ----------------------------------------------------
    def attach_hooks(self, model) -> None:
        torch = pretrain.torch
        from tmt3.core.window_attn import AdditiveQKVHook

        if self._attached_model_id is not None:
            raise RuntimeError("LoRA hooks are already attached")
        scale = self.config.scale
        targets = set(self.config.targets)
        hooks: list[Any] = []
        for index, block_lora in enumerate(self.blocks):
            holder = model.blocks[index]
            block = holder.block
            mlp = model.mlps[index]
            if any(t in targets for t in ("qkv_q", "qkv_k", "qkv_v")):
                a_q = block_lora.qkv_q_A if "qkv_q" in targets else None
                b_q = block_lora.qkv_q_B if "qkv_q" in targets else None
                a_k = block_lora.qkv_k_A if "qkv_k" in targets else None
                b_k = block_lora.qkv_k_B if "qkv_k" in targets else None
                a_v = block_lora.qkv_v_A if "qkv_v" in targets else None
                b_v = block_lora.qkv_v_B if "qkv_v" in targets else None

                def qkv_hook(module, inputs, output, *,
                             a_q=a_q, b_q=b_q, a_k=a_k, b_k=b_k,
                             a_v=a_v, b_v=b_v, scale=scale):
                    x = inputs[0]
                    d = module.out_features // 3
                    parts = []
                    if a_q is not None:
                        parts.append(
                            torch.nn.functional.linear(
                                torch.nn.functional.linear(x, a_q), b_q
                            ) * scale
                        )
                    else:
                        parts.append(torch.zeros_like(output[..., :d]))
                    if a_k is not None:
                        parts.append(
                            torch.nn.functional.linear(
                                torch.nn.functional.linear(x, a_k), b_k
                            ) * scale
                        )
                    else:
                        parts.append(torch.zeros_like(output[..., d : 2 * d]))
                    if a_v is not None:
                        parts.append(
                            torch.nn.functional.linear(
                                torch.nn.functional.linear(x, a_v), b_v
                            ) * scale
                        )
                    else:
                        parts.append(torch.zeros_like(output[..., 2 * d :]))
                    return output + torch.cat(parts, dim=-1)

                hooks.append(
                    block.qkv.register_forward_hook(
                        AdditiveQKVHook(
                            qkv_hook,
                            params=(a_q, b_q, a_k, b_k, a_v, b_v),
                        )
                    )
                )

            if "o" in targets:
                a_o = block_lora.o_A
                b_o = block_lora.o_B

                def o_hook(module, inputs, output, *, a=a_o, b=b_o, scale=scale):
                    x = inputs[0]
                    delta = torch.nn.functional.linear(
                        torch.nn.functional.linear(x, a), b
                    ) * scale
                    return output + delta

                hooks.append(block.o.register_forward_hook(o_hook))

            for name, module in (("gate", mlp.gate), ("up", mlp.up), ("down", mlp.down)):
                if name not in targets:
                    continue
                a = getattr(block_lora, f"{name}_A")
                b = getattr(block_lora, f"{name}_B")

                def linear_hook(module, inputs, output, *, a=a, b=b, scale=scale):
                    x = inputs[0]
                    delta = torch.nn.functional.linear(
                        torch.nn.functional.linear(x, a), b
                    ) * scale
                    return output + delta

                hooks.append(module.register_forward_hook(linear_hook))

        self._hooks = hooks
        self._attached_model_id = id(model)

    def detach_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks = []
        self._attached_model_id = None


def attach_lora(
    model,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    seed: int = 0,
    device=None,
    dtype=None,
) -> LoRAAdapters:
    """Attach a fresh LoRA adapter set to ``model`` (base frozen, adapters trainable).

    The base parameters keep their names and are frozen
    (``requires_grad=False``); only ``model.lora.*`` parameters remain
    trainable.  Initialisation is deterministic from ``seed``.
    """
    torch = pretrain.torch
    if torch is None:
        raise RuntimeError("LoRA needs torch; set TMT_TORCH_SITE")
    if hasattr(model, "lora"):
        raise ValueError("model already has a 'lora' submodule attached")
    config = LoRAConfig(rank=int(rank), alpha=float(alpha))
    # Deterministic CPU init before moving to the target device/dtype.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        adapters = LoRAAdapters(model, config)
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
        adapters.to(device=device, dtype=dtype)
    for name, param in model.named_parameters():
        if not name.startswith("lora."):
            param.requires_grad_(False)
    adapters.attach_hooks(model)
    # Attaching as a child module registers lora.* parameters on the model.
    model.add_module("lora", adapters)
    return adapters


def lora_parameters(model) -> list[Any]:
    """Every trainable adapter parameter of ``model.lora``."""
    adapters = getattr(model, "lora", None)
    if adapters is None:
        return []
    return list(adapters.parameters())


__all__ = [
    "LORA_TARGETS",
    "LoRAAdapters",
    "LoRAConfig",
    "attach_lora",
    "lora_parameters",
]
