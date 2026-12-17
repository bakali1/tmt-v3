"""Pretrain entry point for the Phase 2 bake-off arms (frozen interface).

Reference: unified plan §8 Phase 2 + §5 precision matrix. The trainer is
token-batched over packed sequences, FP16 AMP + GradScaler with FP32 master
weights on T4, FP32 norms/RoPE/softmax/loss/delta state/keys/inversions/gates.
S3 checkpoint sync is wired through train.sync_hook (open_sync_hook): promotion
boundaries enqueue, and a FAILED sync stops the run loudly.

What :func:`train_arm` assembles (unified plan §4.0/§4.1)
---------------------------------------------------------
``tokens -> FrontEnd (tied embed/lm head) -> n_layers blocks -> RMSNorm -> head``
with a SwiGLU MLP after every block. The block stack is the arm:

* ``window`` - every layer is a :class:`~tmt3.core.window_attn.WindowAttention`;
* ``hybrid`` - the ΔΔΔW pattern (3 delta-rule layers + 1 sliding-window layer,
  repeated) using :class:`~tmt3.core.delta_block.DeltaBlock` and
  :class:`~tmt3.core.window_attn.WindowAttention`;
* ``tmt0``   - every layer is a :class:`~tmt3.core.tmt0_block.TMT0Block`.

Packed sequences: the byte stream is cut into ``seq_len + 1`` windows (input,
next-token target) and batches are drawn over windows - no padding, and each
window is an independent span, so recurrent state resets per window (bounded
working state, §4.0).

Precision comes from :attr:`PretrainConfig.precision`: ``fp32`` everywhere, or
``fp16-amp`` (CUDA only) = autocast FP16 forward/backward + GradScaler while the
parameters stay FP32 master weights (§5). Requesting ``fp16-amp`` on CPU is an
error, never a silent downgrade.

Checkpoints and sync
--------------------
Every promotion writes a resumable checkpoint (weights, optimizer state, numpy
RNG state, stream position, step) through :mod:`tmt3.checkpoint_hub`, pushes it
into the local hub and returns its manifest. With ``cfg.sync`` (or an explicit
``sync_hook``) the manifest is enqueued on the :class:`~tmt3.train.sync_hook.SyncHook`
at every promotion, and the hook is drained at session end - a FAILED drain
raises :class:`~tmt3.consolidate.sync.SyncFailedError` and stops the run loudly.
Intermediate promotions carry ``retain=None`` (the CL RETAIN ruler is not
measured during pretraining - UNMEASURED is never a pass, so the queue holds
them); the final checkpoint is enqueued with ``final=True`` and is always
uploadable.

torch is an optional dependency: without it (and without ``$TMT_TORCH_SITE``)
:func:`train_arm` raises a clear RuntimeError while the config dataclass stays
importable.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tmt3 import checkpoint_hub as hub
from tmt3.config import PRECISIONS
from tmt3.core import param_roles
from tmt3.core.delta_block import DeltaBlock
from tmt3.core.frontend import VOCAB_SIZES, FrontEnd
from tmt3.core.tmt0_block import TMT0Block
from tmt3.core.window_attn import WindowAttention
from tmt3.train.sync_hook import open_sync_hook

#: Bake-off arms (unified plan §8 Phase 2).
BAKEOFF_ARMS = ("window", "hybrid", "tmt0")

#: Layer pattern of the hybrid arm: three delta-rule layers then one window.
HYBRID_PATTERN = ("delta", "delta", "delta", "window")

_LN2 = math.log(2.0)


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


@dataclass
class PretrainConfig:
    arm: str = "window"  # one of BAKEOFF_ARMS
    d_model: int = 640
    n_layers: int = 12
    d_ff: int = 1280
    window: int = 512
    chunk: int = 64
    vocab: str = "byte"
    seq_len: int = 1024
    batch_size: int = 8
    lr: float = 3e-4
    wd: float = 0.1
    steps: int = 1000
    seed: int = 0
    precision: str = "fp32"  # "fp16-amp" on T4
    sync: bool = False  # S3: mirror promoted checkpoints to HuggingFace
    out_dir: str = "runs/pretrain"
    extras: dict[str, Any] = field(default_factory=dict)


def _layer_kinds(arm: str, n_layers: int) -> list[str]:
    """Block kind per layer for an arm (``delta`` | ``window`` | ``tmt0``)."""
    n_layers = int(n_layers)
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if arm == "window":
        return ["window"] * n_layers
    if arm == "tmt0":
        return ["tmt0"] * n_layers
    if arm == "hybrid":
        return [HYBRID_PATTERN[i % len(HYBRID_PATTERN)] for i in range(n_layers)]
    raise ValueError(f"unknown arm {arm!r}; expected one of {BAKEOFF_ARMS}")


# ---------------------------------------------------------------------------
# model pieces (defined only when torch is importable)
# ---------------------------------------------------------------------------
if torch is not None:

    class RMSNorm(torch.nn.Module):
        """RMSNorm over the last dimension (§4.1: RMSNorm before the head)."""

        def __init__(self, d_model: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = float(eps)
            self.weight = torch.nn.Parameter(torch.ones(int(d_model)))
            self.param_role = "weight"

        def forward(self, x):
            scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * scale * self.weight

    class SwiGLU(torch.nn.Module):
        """SwiGLU MLP: ``down(silu(gate(x)) * up(x))`` (§4.1)."""

        def __init__(self, d_model: int, d_ff: int) -> None:
            super().__init__()
            self.param_role = "weight"
            self.gate = torch.nn.Linear(int(d_model), int(d_ff), bias=False)
            self.up = torch.nn.Linear(int(d_model), int(d_ff), bias=False)
            self.down = torch.nn.Linear(int(d_ff), int(d_model), bias=False)

        def forward(self, x):
            return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

    class _BlockHolder(torch.nn.Module):
        """Registers a (plain) block's role-tagged parameters in the module tree.

        The frozen block interface exposes its parameters through
        ``parameters()``; :func:`tmt3.core.param_roles.tag_parameters` resolves
        their roles (a block that forgets one fails here, ADR-0011). Registering
        them as real ``nn.Parameter`` attributes is what makes the whole arm one
        ``nn.Module`` for ``.to(device)``, the optimizer and checkpoint naming.
        """

        def __init__(self, block: Any, kind: str) -> None:
            super().__init__()
            self.block = block
            self.kind = kind
            tagged = param_roles.tag_parameters(block)
            index = 0
            for role in param_roles.ROLES:
                for param in tagged[role]:
                    if not isinstance(param, torch.nn.Parameter):
                        raise TypeError(
                            f"{type(block).__name__}.parameters() returned "
                            f"{type(param).__name__}; expected torch.nn.Parameter"
                        )
                    param.param_role = role
                    self.register_parameter(f"p{index}", param)
                    index += 1
            if index == 0:
                raise ValueError(f"{type(block).__name__} declares no parameters")

        def forward(self, x):
            block = self.block
            if self.kind == "delta":
                result = block.chunkwise(x)
            else:  # window / tmt0: the frozen forward(x[, state]) interface
                result = block.forward(x)
            return result[0] if isinstance(result, tuple) else result

    class ArmModel(torch.nn.Module):
        """One bake-off arm: front-end + block stack + norm + tied head."""

        def __init__(self, cfg: PretrainConfig) -> None:
            super().__init__()
            n_heads = int(cfg.extras.get("n_heads", 8))
            self.kinds = _layer_kinds(cfg.arm, cfg.n_layers)
            self.frontend = FrontEnd(cfg.vocab, cfg.d_model)
            self.blocks = torch.nn.ModuleList()
            self.norms = torch.nn.ModuleList()
            self.mlps = torch.nn.ModuleList()
            for kind in self.kinds:
                if kind == "delta":
                    block = DeltaBlock(
                        d_model=cfg.d_model, n_heads=n_heads, chunk=cfg.chunk
                    )
                elif kind == "window":
                    block = WindowAttention(
                        d_model=cfg.d_model, n_heads=n_heads, window=cfg.window
                    )
                else:
                    block = TMT0Block(d_model=cfg.d_model, n_heads=n_heads)
                self.blocks.append(_BlockHolder(block, kind))
                self.norms.append(RMSNorm(cfg.d_model))
                self.mlps.append(SwiGLU(cfg.d_model, cfg.d_ff))
            self.final_norm = RMSNorm(cfg.d_model)

        def forward(self, ids):
            x = self.frontend.embed(ids)
            for holder, norm, mlp in zip(self.blocks, self.norms, self.mlps):
                x = x + holder(x)
                x = x + mlp(norm(x))
            return self.frontend.logits(self.final_norm(x))

else:  # pragma: no cover - exercised only where torch is not installed
    RMSNorm = SwiGLU = _BlockHolder = ArmModel = None


# ---------------------------------------------------------------------------
# data: any supported form -> one byte stream -> token ids
# ---------------------------------------------------------------------------


def _as_bytes(data: Any) -> bytes:
    """Flatten the supported ``data`` forms into one byte stream.

    Accepted: bytes/bytearray/memoryview, str (UTF-8), objects with
    ``tobytes()`` (numpy arrays), path-like objects (read from disk), and
    iterables of any of those, concatenated in order.
    """
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    if isinstance(data, os.PathLike):
        return Path(os.fspath(data)).read_bytes()
    if hasattr(data, "tobytes") and callable(data.tobytes):
        return data.tobytes()
    if isinstance(data, Iterable):
        return b"".join(_as_bytes(chunk) for chunk in data)
    raise TypeError(
        f"unsupported data type {type(data).__name__}: pass bytes, str, a "
        "path-like, an object with tobytes(), or an iterable of those"
    )


def _encode_ids(frontend: FrontEnd, payload: bytes) -> list[int]:
    if getattr(frontend, "kind", "byte") == "byte":
        return list(payload)
    return frontend.encode(payload.decode("utf-8", errors="replace"))


def _validate_config(cfg: PretrainConfig) -> None:
    if cfg.arm not in BAKEOFF_ARMS:
        raise ValueError(f"unknown arm {cfg.arm!r}; expected one of {BAKEOFF_ARMS}")
    if cfg.vocab not in VOCAB_SIZES:
        raise ValueError(f"unknown vocab {cfg.vocab!r}; expected one of {tuple(VOCAB_SIZES)}")
    if cfg.precision not in PRECISIONS:
        raise ValueError(f"unknown precision {cfg.precision!r}; expected one of {PRECISIONS}")
    for name in ("d_model", "n_layers", "d_ff", "window", "chunk", "seq_len",
                 "batch_size", "steps"):
        value = getattr(cfg, name)
        if int(value) < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if int(cfg.seq_len) < 2:
        raise ValueError(f"seq_len must be >= 2, got {cfg.seq_len}")
    if float(cfg.lr) <= 0:
        raise ValueError(f"lr must be positive, got {cfg.lr}")


# ---------------------------------------------------------------------------
# the trainer
# ---------------------------------------------------------------------------


def train_arm(cfg: PretrainConfig, data: Any, sync_hook: Any = None) -> dict:
    """Train one arm and return metrics (bpb±SE, tok/s, parity, checkpoint tags).

    ``data`` is any form :func:`_as_bytes` accepts (bytes, str, path, numpy
    array, or an iterable of those). ``sync_hook`` is a
    :class:`~tmt3.train.sync_hook.SyncHook` (or a fake with ``enqueue`` +
    ``drain_at_exit``); when omitted and ``cfg.sync`` is set, the hook is
    opened for ``cfg.out_dir``. A FAILED drain at session end raises and the
    run stops.
    """
    if torch is None:
        raise RuntimeError(
            "train_arm needs torch; install it or point TMT_TORCH_SITE at the "
            "offline CPU build"
        )
    _validate_config(cfg)
    seed = int(cfg.seed)
    steps = int(cfg.steps)
    batch_size = int(cfg.batch_size)
    seq_len = int(cfg.seq_len)
    promote_every = int(cfg.extras.get("promote_every", 0) or 0)
    tolerance = float(cfg.extras.get("no_regression_tol", 0.02))
    clip = float(cfg.extras.get("grad_clip", 1.0))
    val_fraction = float(cfg.extras.get("val_fraction", 0.1))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.precision == "fp16-amp"
    if use_amp and device.type != "cuda":
        raise ValueError(
            "precision 'fp16-amp' requires a CUDA device (T4 profile, §5); "
            "the CPU profile is fp32"
        )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = ArmModel(cfg).to(device)
    params_by_role = param_roles.tag_parameters(model)
    optimizer = param_roles.build_optimizer(params_by_role, lr=cfg.lr, wd=cfg.wd)
    param_names = {id(p): name for name, p in model.named_parameters()}

    hook = sync_hook
    if hook is None and cfg.sync:
        hook = open_sync_hook(out_dir)

    # -- packed sequences ---------------------------------------------------
    frontend = model.frontend
    payload = _as_bytes(data)
    tokens = _encode_ids(frontend, payload)
    if not tokens:
        raise ValueError("data is empty: at least one token is required")
    # Bits-per-byte needs bytes per token; the byte arm is exactly 1.
    bytes_per_token = (len(payload) / len(tokens)) if len(tokens) else 1.0
    ids = np.asarray(tokens, dtype=np.int64)
    need = seq_len + 1
    while ids.size < 2 * need:  # tiny streams: tile to fill one train + one val
        ids = np.concatenate([ids, ids])
    n_windows = int(ids.size // need)
    windows = torch.from_numpy(ids[: n_windows * need].reshape(n_windows, need).copy())
    inputs, targets = windows[:, :-1], windows[:, 1:]
    n_val = min(max(1, int(round(n_windows * val_fraction))), n_windows - 1)
    train_x, train_y = inputs[:-n_val], targets[:-n_val]
    val_x, val_y = inputs[-n_val:], targets[-n_val:]
    n_train = int(train_x.shape[0])

    order: list[int] = []

    def next_batch():
        if len(order) < batch_size:
            order.extend(int(i) for i in rng.permutation(n_train))
        idx = [order.pop(0) for _ in range(batch_size)]
        return train_x[idx].to(device), train_y[idx].to(device)

    # -- loss / eval --------------------------------------------------------
    def forward_loss(x, y):
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(x)
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )

    def eval_metrics():
        model.eval()
        losses = []
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            for i in range(n_val):
                logits = model(val_x[i : i + 1].to(device))
                losses.append(
                    float(
                        torch.nn.functional.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            val_y[i : i + 1].to(device).reshape(-1),
                        )
                    )
                )
        model.train()
        val_loss = float(np.mean(losses))
        spread = (
            float(np.std(losses, ddof=1) / math.sqrt(len(losses)))
            if len(losses) > 1
            else 0.0
        )
        to_bpb = 1.0 / (_LN2 * bytes_per_token)
        return val_loss, val_loss * to_bpb, spread * to_bpb

    # -- promotions + checkpoint sync --------------------------------------
    checkpoints: list[str] = []
    last_manifest = None
    best_bpb: float | None = None
    tokens_seen = 0

    def optimizer_state() -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {}
        for group in optimizer.param_groups:
            for param in group["params"]:
                name = param_names[id(param)]
                for key, value in optimizer.state.get(param, {}).items():
                    if torch.is_tensor(value):
                        state[f"{name}.{key}"] = value.detach().cpu().numpy()
                    else:
                        state[f"{name}.{key}"] = np.asarray(value)
        return state

    def promote(step: int, *, final: bool):
        nonlocal last_manifest, best_bpb
        val_loss, bpb, bpb_se = eval_metrics()
        # RETAIN is a CL-ruler quantity: not measured during pretraining, so
        # it stays None (UNMEASURED is never a pass). NO-REGRESSION is measured
        # against the best bpb seen so far in this session.
        no_regression = None if best_bpb is None else bpb <= best_bpb * (1.0 + tolerance)
        if best_bpb is None or bpb < best_bpb:
            best_bpb = bpb
        tag = f"{cfg.arm}-final-step{step:06d}" if final else f"{cfg.arm}-step{step:06d}"
        path = out_dir / "checkpoints" / f"{tag}.npz"
        hub.save_checkpoint(
            path,
            params={name: p.detach().cpu().numpy() for name, p in model.named_parameters()},
            optimizer=optimizer_state(),
            rng=rng,
            stream_pos=tokens_seen,
            step=step,
        )
        manifest = hub.push(path, tag=tag)
        if hook is not None:
            hook.enqueue(
                manifest,
                promoted=True,
                retain=None,
                no_regression=no_regression,
                final=final,
            )
        checkpoints.append(tag)
        last_manifest = manifest
        return val_loss, bpb, bpb_se

    # -- training loop ------------------------------------------------------
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        x, y = next_batch()
        loss = forward_loss(x, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        tokens_seen += int(x.numel())
        if promote_every and step % promote_every == 0 and step < steps:
            promote(step, final=False)
    elapsed = time.perf_counter() - started

    val_loss, bpb, bpb_se = promote(steps, final=True)
    metrics = {
        "arm": cfg.arm,
        "seed": seed,
        "steps": steps,
        "tokens": tokens_seen,
        "loss": losses[-1],
        "loss_tail": losses[-10:],
        "val_loss": val_loss,
        "bpb": bpb,
        "bpb_se": bpb_se,
        "tok_per_s": tokens_seen / elapsed if elapsed > 0 else float("inf"),
        "precision": cfg.precision,
        "device": str(device),
        "bytes_per_token": bytes_per_token,
        "checkpoints": checkpoints,
        "final_manifest": None if last_manifest is None else last_manifest.to_dict(),
        "parameter_roles": {
            role: len(params) for role, params in params_by_role.items() if params
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if hook is not None:
        # Session end: a FAILED drain raises SyncFailedError - stop loudly.
        hook.drain_at_exit()
    return metrics
