"""Stateful (KV-cached) greedy decode for the assembled bake-off arms.

Reference: unified plan §8 Phase 2 (MX150 inference floor) and §4.1 (the arm
stack). This module is inference plumbing only: ``ArmModel.forward`` stays
the training/parity path, byte-identical, and the §4.4 parity contracts are
unchanged. Here the SAME ``ArmModel`` layers are walked with per-layer state:

    front-end embed -> [pre-norm block + MLP residual] x n_layers
        -> final norm -> tied logits

Per-layer state is activation, never weights or parameters:

* ``window`` (:class:`~tmt3.core.window_attn.WindowAttention`) carries a
  :class:`~tmt3.core.window_attn.WindowKVCache` - bounded to ``window``
  already-RoPE-rotated keys/values plus the absolute position;
* ``delta`` (:class:`~tmt3.core.delta_block.DeltaBlock`) carries a
  :class:`~tmt3.core.delta_block.DeltaState` - the FP32 ``[B, H, K, V]``
  key->value matrix plus the absolute position. Prefill of the prompt uses the
  chunkwise-parallel form ``chunkwise(x, state)``; one-token steps use the
  sequential recurrence ``recurrent(x, state)``;
* ``tmt0`` (:class:`~tmt3.core.tmt0_block.TMT0Block`) carries a
  :class:`~tmt3.core.tmt0_block.TMT0State` - the FP32 ``[B, d_model]``
  recurrent trace, consumed by the frozen ``forward(x, state)``.

:func:`prefill` processes the prompt and returns ``(logits, state)``;
:func:`step` processes one token and returns ``(logits, state)`` for the next
position. Every call returns NEW state objects: an input state is never
mutated, exactly like the blocks it wraps.

The serving loop (:func:`greedy_decode`) additionally uses
:func:`serving_prefill` / :func:`serving_step`: window layers are converted to
a preallocated ring workspace that the loop appends to in place. That
workspace is private to the loop - the value API above keeps its
never-mutated contract - and it removes the per-step ``torch.cat`` cache copy
from the hot path.

torch is not a repo dependency: the module imports without it, and the
functions raise a clear error when called without torch (or without
``$TMT_TORCH_SITE`` pointing at an offline CPU site-packages).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any

from tmt3.core.delta_block import DeltaState
from tmt3.core.tmt0_block import TMT0State
from tmt3.core.window_attn import WindowKVCache, ring_cache_from


# ---------------------------------------------------------------------------
# optional torch (same convention as the blocks this helper walks)
# ---------------------------------------------------------------------------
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


def _require_torch():
    if torch is None:
        raise RuntimeError(
            "stateful decode needs torch; install it or point TMT_TORCH_SITE at "
            "the offline CPU build."
        )
    return torch


def _inference_mode(fn):
    """Run a decode entry point under ``torch.inference_mode()`` when torch exists.

    Decode is inference plumbing - no autograd graph is ever needed - and
    inference mode drops the graph/version-counter bookkeeping that even
    ``no_grad`` still pays for. Without torch the function is returned
    unchanged so it keeps raising its own clear "needs torch" error.
    """
    if torch is None:
        return fn
    return torch.inference_mode()(fn)


#: Layer kinds the decode walk knows (the ArmModel block kinds).
DECODE_LAYER_KINDS = ("window", "delta", "tmt0")


@dataclass
class DecodeState:
    """Per-layer decode state plus the absolute position of the next token.

    ``layers[i]`` is the state of ``model.blocks[i]`` (WindowKVCache, DeltaState
    or TMT0State); ``pos`` is the number of tokens already consumed. All of it
    is activation - never a weight or parameter - and every decode call returns
    a new DecodeState instead of mutating this one.
    """

    layers: list[Any] = field(default_factory=list)
    pos: int = 0

    def __len__(self) -> int:
        return len(self.layers)


def _check_model(model) -> None:
    for attr in ("frontend", "blocks", "norms", "mlp_norms", "mlps", "final_norm"):
        if not hasattr(model, attr):
            raise TypeError(
                f"model must be an assembled ArmModel with {attr!r}, "
                f"got {type(model).__name__}"
            )


def _check_ids(ids) -> None:
    t = _require_torch()
    if not isinstance(ids, t.Tensor):
        raise TypeError(f"ids must be a torch.Tensor, got {type(ids).__name__}")
    if ids.dim() != 2:
        raise ValueError(f"ids must be [B, T], got shape {tuple(ids.shape)}")
    if ids.shape[1] < 1:
        raise ValueError("ids must contain at least one token")


def _prefill_layer(holder, x):
    """One layer's prefill: full prompt through the block, starting from zero state."""
    kind = getattr(holder, "kind", None)
    block = holder.block
    if kind == "window":
        return block.forward(x)
    if kind == "delta":
        return block.chunkwise(x)
    if kind == "tmt0":
        return block.forward(x)
    raise ValueError(
        f"unknown block kind {kind!r}; expected one of {DECODE_LAYER_KINDS}"
    )


def _step_layer(holder, x, layer_state):
    """One layer's single-token step, carrying ``layer_state``."""
    kind = getattr(holder, "kind", None)
    block = holder.block
    if kind == "window":
        return block.forward(x, layer_state)
    if kind == "delta":
        return block.recurrent(x, layer_state)
    if kind == "tmt0":
        return block.forward(x, layer_state)
    raise ValueError(
        f"unknown block kind {kind!r}; expected one of {DECODE_LAYER_KINDS}"
    )


def _run_layer(model, index: int, x, layer_state=None, *, prefill: bool) -> tuple[Any, Any]:
    """The ArmModel residual sandwich for one layer, with or without state.

    Mirrors ``ArmModel.forward`` exactly: ``x = x + block(norm(x))`` then
    ``x = x + mlp(mlp_norm(x))`` - the only difference is that the block call
    may carry state instead of being stateless.
    """
    holder = model.blocks[index]
    norm = model.norms[index]
    mlp_norm = model.mlp_norms[index]
    mlp = model.mlps[index]
    hidden = norm(x)
    if prefill:
        out, new_state = _prefill_layer(holder, hidden)
    else:
        out, new_state = _step_layer(holder, hidden, layer_state)
    x = x + out
    x = x + mlp(mlp_norm(x))
    return x, new_state


@_inference_mode
def prefill(model, ids):
    """Process a prompt and return ``(logits [B, T, V], DecodeState)``.

    The prompt runs through every layer once (chunkwise for delta layers, the
    full-sequence forward for window/TMT0) and the returned state holds each
    layer's carried activation for the following :func:`step` calls.
    """
    _require_torch()
    _check_model(model)
    _check_ids(ids)
    x = model.frontend.embed(ids)
    layers: list[Any] = []
    for index in range(len(model.blocks)):
        x, layer_state = _run_layer(model, index, x, prefill=True)
        layers.append(layer_state)
    logits = model.frontend.logits(model.final_norm(x))
    return logits, DecodeState(layers=layers, pos=int(ids.shape[1]))


def _check_step(model, token_ids, state) -> None:
    """Argument validation shared by :func:`step` and :func:`serving_step`."""
    _check_model(model)
    _check_ids(token_ids)
    if token_ids.shape[1] != 1:
        raise ValueError(
            f"step takes exactly one token, got {token_ids.shape[1]}"
        )
    if not isinstance(state, DecodeState):
        raise TypeError(f"state must be a DecodeState, got {type(state)!r}")
    if len(state.layers) != len(model.blocks):
        raise ValueError(
            f"state has {len(state.layers)} layers but the model has "
            f"{len(model.blocks)}"
        )


@_inference_mode
def step(model, token_ids, state: DecodeState):
    """Process ONE token and return ``(logits [B, 1, V], DecodeState)``.

    ``state`` comes from :func:`prefill` (or a previous step). Delta layers use
    the recurrent form, window layers append to their bounded KV cache, TMT0
    layers carry their trace - each with the absolute position in the state.
    """
    t = _require_torch()
    _check_step(model, token_ids, state)
    x = model.frontend.embed(token_ids)
    layers: list[Any] = []
    for index in range(len(model.blocks)):
        x, layer_state = _run_layer(
            model, index, x, state.layers[index], prefill=False
        )
        layers.append(layer_state)
    logits = model.frontend.logits(model.final_norm(x))
    return logits, DecodeState(layers=layers, pos=int(state.pos) + 1)


# ---------------------------------------------------------------------------
# serving path: preallocated ring KV workspace (window layers only)
# ---------------------------------------------------------------------------
@_inference_mode
def serving_prefill(model, ids):
    """Prefill for the serving loop: window layers become ring workspaces.

    Same logits and position as :func:`prefill`; the difference is that every
    window layer's cache is converted (once, via
    :func:`~tmt3.core.window_attn.ring_cache_from`) into a preallocated
    ``ring=True`` buffer of exactly ``window`` slots. :func:`serving_step`
    appends to those buffers in place, so the steady-state loop does no
    ``torch.cat`` and never reallocates a cache tensor. The value cache built
    by :func:`prefill` is not modified and not referenced by the result.
    """
    logits, state = prefill(model, ids)
    layers: list[Any] = []
    for holder, layer in zip(model.blocks, state.layers):
        if getattr(holder, "kind", None) == "window":
            layer = ring_cache_from(layer, holder.block.window)
        layers.append(layer)
    return logits, DecodeState(layers=layers, pos=state.pos)


@_inference_mode
def serving_step(model, token_ids, state: DecodeState):
    """One-token step over a serving state from :func:`serving_prefill`.

    Window layers append to their ring workspace IN PLACE (the returned state
    shares those workspace objects and their positions advance); delta/TMT0
    layers keep the immutable value semantics of :func:`step`. The logits
    match :func:`step` within the §4.4 fp32 band.

    This is a serving-loop API, not a value API: unlike :func:`step` it does
    not preserve the input state's window caches. Use :func:`step` when the
    input state must remain untouched.
    """
    _require_torch()
    _check_step(model, token_ids, state)
    x = model.frontend.embed(token_ids)
    layers: list[Any] = []
    for index in range(len(model.blocks)):
        holder = model.blocks[index]
        layer_state = state.layers[index]
        if (
            getattr(holder, "kind", None) == "window"
            and isinstance(layer_state, WindowKVCache)
            and layer_state.ring
        ):
            # Ring workspace: mutate in place, skip the generic residual walk.
            hidden = model.norms[index](x)
            out = holder.block.forward_ring_(hidden, layer_state)
            x = x + out
            x = x + model.mlps[index](model.mlp_norms[index](x))
            layers.append(layer_state)
        else:
            x, layer_state = _run_layer(
                model, index, x, layer_state, prefill=False
            )
            layers.append(layer_state)
    logits = model.frontend.logits(model.final_norm(x))
    return logits, DecodeState(layers=layers, pos=int(state.pos) + 1)


def greedy_decode(model, ids, max_new_tokens: int):
    """Greedy continuation of ``ids`` with stateful prefill + one-token steps.

    Returns the grown ``[B, T + max_new_tokens]`` ids. The next token is the
    argmax of the last-position logits, exactly like the naive loop - only the
    per-layer cache makes it O(1) per step instead of re-running the prompt.

    The loop runs on the serving path (:func:`serving_prefill` +
    :func:`serving_step`): window layers use their preallocated ring buffer,
    everything else is unchanged. The ring workspace is private to this call.
    """
    t = _require_torch()
    max_new_tokens = int(max_new_tokens)
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if max_new_tokens == 0:
        return ids
    logits, state = serving_prefill(model, ids)
    next_id = t.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    out = [ids, next_id]
    for _ in range(max_new_tokens - 1):
        logits, state = serving_step(model, next_id, state)
        next_id = t.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        out.append(next_id)
    return t.cat(out, dim=1)
