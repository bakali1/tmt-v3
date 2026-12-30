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

Delta RoPE - an explicit decision, not an omission
--------------------------------------------------
Delta layers are assembled with ``use_rope=False`` (the :class:`DeltaBlock`
default): their keys are L2-normalized and content-addressed, and the delta
state is already order-sensitive through its sequential key->value writes, so
no positional rotation is applied there. RoPE applies to window attention,
where exact local copy/recall needs positions. This is a recorded decision -
the default is not flipped without a parity + bpb measurement.

Delta kernel (Arm B: compiled FLA Triton chunkwise, scale=1.0, FP32 state)
--------------------------------------------------------------------------
``extras["delta_kernel"]`` selects the delta chunkwise kernel: ``"reference"``
(the pure-PyTorch form, default) or ``"fla"`` (the FLA Triton kernel - the
locked D1 Arm B definition, ADR-0019). Every run records
``delta_kernel: {"requested": ..., "used": ..., "reason": ...}`` in its
metrics; when ``"fla"`` cannot run (no CUDA, ``fla`` missing, kernel error) the
block falls back to the reference path and the exact reason is recorded -
never silently. The real-kernel parity check runs one-off on the T4 during
bake-off setup and is recorded in RESULTS: ``fla`` cannot execute without
CUDA, so the CPU gate covers the dispatch and the recorded fallback only.

Parity contracts (§4.4)
-----------------------
:func:`train_arm` runs the contracted checks on a small fixed probe batch
against the REAL blocks it assembled (never fakes):

* delta layers - chunkwise-parallel vs sequential-recurrent outputs and
  carried state (``delta_chunkwise_vs_sequential``);
* TMT0 layers - trace vs full BPTT, reported SPLIT as
  ``tmt0_trace_within_layer`` (exactness, gated) and
  ``tmt0_trace_end_to_end`` (the cross-layer feedback gap F7 asks to measure
  and price - reported, never hidden);
* window attention - no recurrent parity contract, recorded as
  ``{"kind": "window", "pass": None, "reason": "n/a - no recurrent parity contract"}``,
  never omitted.

A GATED check is one ``parity`` entry ``{kind, value, tol, gated: true, pass}``,
with a per-check ``parity_tol``; a failed gated check makes ``parity_pass``
false (the bake-off runner then rejects the arm's eligibility). Tolerances are
dtype-aware: 1e-4 for fp32 and 1e-3 for fp16/bfloat16 - the same rule as
``tools/bench_kernel.py`` and ``tools/run_bakeoff.py``.

A PRICED check is ``{kind, value, gated: false, pass: None}`` with NO ``tol``:
the number is measured and recorded in every artefact, but it has no pass/fail
and never flips ``parity_pass`` (LOCKED 2026-12-17: within-layer is the gate,
end-to-end is priced). ``tmt0_trace_end_to_end`` is priced: the cross-layer
feedback gap of F7 is a cost, not a correctness gate.

Precision comes from :attr:`PretrainConfig.precision`: ``fp32`` everywhere, or
``fp16-amp`` (CUDA only) = autocast FP16 forward/backward + GradScaler while the
parameters stay FP32 master weights (§5). Requesting ``fp16-amp`` on CPU is an
error, never a silent downgrade. GradScaler overflow skips are counted
(``skipped_steps``): a promotion refuses to checkpoint an optimizer that has no
state yet, because such a checkpoint would not be resumable.

Checkpoints and sync
--------------------
Every promotion writes a resumable checkpoint (weights, optimizer state, numpy
RNG state, stream position, step) through :mod:`tmt3.checkpoint_hub`, pushes it
into the local hub and returns its manifest. With ``cfg.sync`` (or an explicit
``sync_hook``) the manifest is enqueued on the :class:`~tmt3.train.sync_hook.SyncHook`
at every promotion, and the hook is drained at session end - a FAILED drain
raises :class:`~tmt3.consolidate.sync.SyncFailedError` and stops the run loudly.
Intermediate promotions carry ``retain=None`` (the CL RETAIN ruler is not
measured during pretraining). The training hook's default policy is
:meth:`~tmt3.consolidate.sync.SyncPolicy.pretraining` (``retain_required=False``),
so a promoted intermediate is admitted on its NO-REGRESSION verdict - a
measured regression still vetoes - and actually reaches the configured mirror;
the final checkpoint is enqueued with ``final=True`` and is always uploadable.
The strict default policy (RETAIN >= 0.90 required) is unchanged for
consolidation flows.

Gradient accumulation
---------------------
``cfg.extras["grad_accum"]`` (default 1, validated >= 1) keeps the effective
batch at ``batch_size x grad_accum`` micro-batches per optimizer step. Each
outer loop iteration is ONE optimizer step: it consumes ``grad_accum``
micro-batches, scales each micro-batch loss by ``1 / grad_accum`` before
backward (and before GradScaler scaling under AMP), and calls the clipped
optimizer step once on the accumulated gradients. ``optimizer_steps``,
``skipped_steps``, ``step`` and promotion boundaries stay in optimizer-step
units; ``tokens_seen`` counts every token from all micro-batches. The
per-step ``losses`` entry is the mean of the unscaled micro-batch losses.
Checkpoints are written only after a whole optimizer step, so a resume never
carries a partial accumulation buffer (the buffer is cleared by
``zero_grad`` after every optimizer step); resume cuts must use the same
``grad_accum`` and ``steps``/checkpoint step stay in optimizer-step units.

Resume
------
Every promotion checkpoint is fully resumable: ``cfg.resume_from`` (explicit
``.npz`` path) or ``cfg.resume=True`` (newest checkpoint under
``out_dir/checkpoints``) restores weights, AdamW moments + step, GradScaler
state, numpy and torch (CPU/CUDA) RNG, the shuffled-epoch buffer and the
step/token counters. A run split at step N and resumed to the same total
reproduces the unbroken run exactly on the same device.

torch.compile
-------------
``cfg.extras["torch_compile"]`` (default False) wraps the assembled arm in
``torch.compile`` in the default mode (no ``max-autotune``) after the parity
checks and after the optimizer is built - the optimizer keeps referencing the
underlying parameters, which the compiled module shares. Checkpoints are
written and restored through the unwrapped module (``model._orig_mod``), so
saved parameter names never carry the wrapper's ``_orig_mod.`` prefix and a
compiled run resumes exactly like an eager one. The metrics record
``torch_compile`` and ``torch_compile_backend`` (when the backend is known).

torch is an optional dependency: without it (and without ``$TMT_TORCH_SITE``)
:func:`train_arm` raises a clear RuntimeError while the config dataclass stays
importable.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tmt3 import checkpoint_hub as hub
from tmt3.config import PRECISIONS
from tmt3.core import param_roles
from tmt3.core.delta_block import DELTA_KERNELS, DeltaBlock
from tmt3.core.frontend import VOCAB_SIZES, FrontEnd
from tmt3.core.tmt0_block import TMT0Block
from tmt3.core.window_attn import WindowAttention
from tmt3.train.sync_hook import open_sync_hook

#: Bake-off arms (unified plan §8 Phase 2).
BAKEOFF_ARMS = ("window", "hybrid", "tmt0")

#: Layer pattern of the hybrid arm: three delta-rule layers then one window.
HYBRID_PATTERN = ("delta", "delta", "delta", "window")

_LN2 = math.log(2.0)

# ---------------------------------------------------------------------------
# §4.4 parity contracts (dtype-aware; the same rule as tools/bench_kernel.py
# and tools/run_bakeoff.py)
# ---------------------------------------------------------------------------

#: Parity tolerance for fp32: the contract is an fp32-vs-fp32 claim (algorithm
#: exactness), so 1e-4 (§4.4).
PARITY_TOL = 1e-4

#: Parity tolerance for fp16/bfloat16: half precision carries ~3 decimal
#: digits, so a half-precision arm is judged at 1e-3.
PARITY_TOL_HALF = 1e-3

#: Canonical dtype name -> parity tolerance.
PARITY_TOL_BY_DTYPE = {
    "float32": PARITY_TOL,
    "float16": PARITY_TOL_HALF,
    "bfloat16": PARITY_TOL_HALF,
}

#: :attr:`PretrainConfig.precision` -> the dtype that precision computes in (§5).
PRECISION_DTYPES = {"fp32": "float32", "fp16-amp": "float16"}

#: Probe shape of the in-trainer parity checks: a small fixed batch, drawn from
#: its own generator so the training stream is never perturbed.
PARITY_BATCH = 2
PARITY_SEED = 20261217

#: Std of the tied embedding/lm-head init used by :class:`ArmModel`.
#: ``nn.Embedding``'s N(0, 1) default survives the tie (the head's own init is
#: discarded), and after the final RMSNorm the hidden state has norm
#: ``sqrt(d_model)`` - so the step-0 logits are O(d_model), with an O(d_model)
#: margin on the token's own row when the residual is aligned with it (the TMT0
#: arm). That is a step-0 CE of hundreds of nats instead of ~ln(vocab), and an
#: fp16 overflow in the AMP backward. 0.01 keeps the logits O(1) at the
#: bake-off width (d_model 640): measured step-0 CE 5.55-6.40 nats on all arms.
EMBED_INIT_STD = 0.01


def parity_tolerance(dtype: str = "float32") -> float:
    """Dtype-aware §4.4 tolerance: fp32 -> 1e-4, fp16/bfloat16 -> 1e-3.

    Accepts a canonical dtype (``float32``/``float16``/``bfloat16``) or a
    :class:`PretrainConfig` precision (``fp32``/``fp16-amp``). An unknown name
    falls back to the fp32 default, exactly like
    ``tools/run_bakeoff.parity_tolerance``.
    """
    name = str(dtype).lower()
    canonical = PRECISION_DTYPES.get(name, name)
    return PARITY_TOL_BY_DTYPE.get(canonical, PARITY_TOL)


class ParityEntry(dict):
    """One §4.4 parity check: a mapping that still reads as its value.

    The metrics contract records per-check entries
    ``{kind, value, tol, pass}``; ``tools/run_bakeoff.normalize_parity``
    consumes a parity value as a number (``float(value)``). This entry is both:
    it is the mapping, and ``float(entry)`` is its relative error.
    """

    def __float__(self) -> float:
        return float(self["value"])


def _parity_entry(
    kind: str,
    value=None,
    tol=None,
    reason: str | None = None,
    *,
    gated: bool = True,
) -> ParityEntry:
    """One gated parity entry; ``pass`` is computed from value/tol, never supplied.

    ``gated=False`` records a PRICED metric instead: the value is kept, the
    entry carries no ``tol`` and ``pass`` stays ``None`` (no pass/fail - the
    locked §4.4/F7 split). A priced entry never contributes to ``parity_pass``.
    """
    if value is None:
        return ParityEntry(
            {"kind": kind, "pass": None, "reason": reason or "not measured"}
        )
    if not gated:
        return ParityEntry(
            {
                "kind": kind,
                "value": float(value),
                "gated": False,
                "pass": None,
                "reason": reason or "priced metric: measured and recorded, no pass/fail",
            }
        )
    return ParityEntry(
        {
            "kind": kind,
            "value": float(value),
            "tol": float(tol),
            "gated": True,
            "pass": bool(float(value) <= float(tol)),
        }
    )


def _rel_err(got, exact) -> float:
    """Relative L2 (Frobenius) error ``||got - exact|| / ||exact||`` in float64.

    A non-finite input (a NaN/Inf block output) or a non-finite result returns
    ``math.inf``, never NaN: a gated check compares ``value <= tol`` (so inf
    fails), while ``max(worst, nan)`` would keep the old worst and report a
    false PASS on a gated contract.
    """
    got = got.detach().double()
    exact = exact.detach().double()
    if not (bool(torch.isfinite(got).all()) and bool(torch.isfinite(exact).all())):
        return math.inf
    value = float((got - exact).norm() / exact.norm().clamp_min(1e-30))
    return value if math.isfinite(value) else math.inf


def _state_of(state):
    """The tensor inside a block state (``DeltaState``/``TMT0State`` expose ``.s``)."""
    return getattr(state, "s", state)


def _strict_json(payload):
    """Recursively make ``payload`` strict JSON: non-finite floats -> a marker.

    ``json.dumps`` would otherwise write the non-standard ``NaN``/``Infinity``
    literals for a non-finite parity value (e.g. inf from a NaN chunkwise
    output). The returned metrics dict keeps the measured value; only the
    written artefact is made strict.
    """
    if isinstance(payload, dict):
        return {str(key): _strict_json(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_strict_json(value) for value in payload]
    if isinstance(payload, np.floating):
        payload = float(payload)
    if isinstance(payload, float) and not math.isfinite(payload):
        return f"non-finite({payload!r})"
    return payload


def _parity_probe(cfg: PretrainConfig, device):
    """``(x, readout)`` fixed probe batch ``[B, T, d_model]`` for the checks.

    ``T`` spans more than one chunk when the config allows it, so the delta
    check exercises the cross-chunk state path; the generator is local and
    seeded, so the probe never touches the training RNG.
    """
    batch = max(1, min(int(cfg.batch_size), PARITY_BATCH))
    steps = max(2, min(int(cfg.seq_len), int(cfg.chunk) + 1))
    generator = torch.Generator().manual_seed(PARITY_SEED)
    x = torch.randn(batch, steps, int(cfg.d_model), generator=generator)
    readout = torch.randn(batch, steps, int(cfg.d_model), generator=generator)
    return x.to(device), readout.to(device)


def _clear_grads(block) -> None:
    for param in block.parameters():
        param.grad = None


def _delta_parity(blocks, x, tol: float) -> ParityEntry:
    """Chunkwise-parallel vs sequential-recurrent outputs + carried state."""
    worst = 0.0
    with torch.no_grad():
        for block in blocks:
            out_chunk, state_chunk = block.chunkwise(x)
            out_seq, state_seq = block.recurrent(x)
            worst = max(worst, _rel_err(out_chunk, out_seq))
            s_chunk, s_seq = _state_of(state_chunk), _state_of(state_seq)
            if s_chunk is not None and s_seq is not None:
                worst = max(worst, _rel_err(s_chunk, s_seq))
    return _parity_entry("delta_chunkwise_vs_sequential", worst, tol)


def _tmt0_within_layer(blocks, x, readout, tol: float) -> ParityEntry:
    """Trace decay-gradient vs full BPTT, per block, worst over the stack."""
    worst = 0.0
    for block in blocks:
        out, _ = block.forward(x)
        (out * readout).sum().backward()
        exact = block.decay.grad.detach().clone()
        _clear_grads(block)
        got = block.trace(x).backward(readout)["decay"]
        worst = max(worst, _rel_err(got, exact))
    return _parity_entry("tmt0_trace_within_layer", worst, tol)


def _tmt0_end_to_end(blocks, x, readout) -> ParityEntry:
    """Trace-based vs BPTT decay gradients through the whole block stack.

    Each block's trace receives the trace-based ``dL/dx`` of the block after
    it, so the cross-layer feedback chain is lost - the F7 gap, measured here
    (worst block) instead of hidden. PRICED: it is a cost of the substrate, not
    a correctness gate, so it has no tolerance and no pass/fail.
    """
    hidden = x
    for block in blocks:
        hidden, _ = block.forward(hidden)
    (hidden * readout).sum().backward()
    exact = [block.decay.grad.detach().clone() for block in blocks]
    for block in blocks:
        _clear_grads(block)

    traces = [blocks[0].trace(x)]
    for block in blocks[1:]:
        traces.append(block.trace(traces[-1].out))
    incoming = readout
    got: list = [None] * len(traces)
    for index in reversed(range(len(traces))):
        result = traces[index].backward(incoming)
        got[index] = result["decay"]
        incoming = result["x"]

    worst = max(_rel_err(a, b) for a, b in zip(got, exact))
    return _parity_entry("tmt0_trace_end_to_end", worst, gated=False)


def _parity_report(model, cfg: PretrainConfig, device, use_amp: bool) -> dict:
    """§4.4 contracted checks for the assembled arm, one entry per check.

    Runs against the REAL blocks in ``model`` on the fixed probe batch. The
    window arm has no recurrent parity contract: it records the n/a entry
    (pass None + reason) instead of omitting the field. TMT0 records its
    within-layer exactness as a GATED check (dtype-aware tol) and the
    cross-layer end-to-end gap as a PRICED one (value, no tol, pass None).
    """
    tol = parity_tolerance(cfg.precision)
    x, readout = _parity_probe(cfg, device)
    delta_blocks = [holder.block for holder in model.blocks if holder.kind == "delta"]
    tmt0_blocks = [holder.block for holder in model.blocks if holder.kind == "tmt0"]

    checks: dict[str, ParityEntry] = {}
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        if delta_blocks:
            checks["chunkwise_vs_sequential"] = _delta_parity(delta_blocks, x, tol)
        if tmt0_blocks:
            checks["trace_vs_bptt_within_layer"] = _tmt0_within_layer(
                tmt0_blocks, x, readout, tol
            )
            checks["trace_vs_bptt_end_to_end"] = _tmt0_end_to_end(
                tmt0_blocks, x, readout
            )
        if not checks:
            checks["window"] = _parity_entry(
                "window", reason="n/a - no recurrent parity contract"
            )
    return checks


def _delta_kernel_report(model) -> dict:
    """Requested vs actually used delta chunkwise kernel (+ fallback reason).

    ``extras['delta_kernel']`` is the request; every :class:`DeltaBlock`
    resolves it (CUDA + ``fla`` import) and records what it used. A fallback is
    never silent: its exact reason lands here (deduplicated over the stack) and
    in the metrics under ``delta_kernel``. Arms without delta layers report
    ``used=None`` with the reason instead of omitting the field.
    """
    holders = [
        holder
        for holder in getattr(model, "blocks", [])
        if getattr(holder, "kind", None) == "delta"
    ]
    requested = getattr(model, "delta_kernel", "reference")
    if not holders:
        return {
            "requested": requested,
            "used": None,
            "reason": "no delta layers in this arm",
        }
    used: list = []
    reasons: list[str] = []
    for holder in holders:
        report = getattr(holder.block, "kernel_report", None)
        if not callable(report):
            used.append(None)
            continue
        entry = report()
        used.append(entry.get("used"))
        reason = entry.get("reason")
        if reason and reason not in reasons:
            reasons.append(reason)
    if any(value is None for value in used):
        used_kernel = None
        reasons.append("kernel status not reported by the delta block")
    elif all(value == "fla" for value in used):
        used_kernel = "fla"
    else:
        used_kernel = "reference"
    return {
        "requested": requested,
        "used": used_kernel,
        "reason": "; ".join(reasons) or None,
    }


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
    #: Resume the newest checkpoint under ``out_dir/checkpoints`` (see
    #: :func:`train_arm`); ignored when ``resume_from`` is set.
    resume: bool = False
    #: Explicit checkpoint path (``.npz``) to resume from - overrides ``resume``.
    resume_from: str | None = None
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


def _declared_block_roles(block):
    """The block's own role declaration (ADR-0011), or None."""
    for attr in ("parameter_roles", "param_roles", "role_map"):
        declared = getattr(block, attr, None)
        if callable(declared):
            roles = declared()
            if isinstance(roles, Mapping):
                return roles
    params = getattr(block, "parameters", None)
    if callable(params) and not (torch is not None and isinstance(block, torch.nn.Module)):
        roles = params()
        if isinstance(roles, Mapping):
            return roles
    return None


def _named_block_parameters(block) -> list:
    """``(name, parameter)`` pairs for one block, in a stable order."""
    named = getattr(block, "named_parameters", None)
    if callable(named):
        result = named()
        items = list(result.items()) if isinstance(result, Mapping) else list(result)
        if items and all(isinstance(item, tuple) and len(item) == 2 for item in items):
            return [(str(name), param) for name, param in items]
    params = block.parameters()
    items = list(params.items()) if isinstance(params, Mapping) else list(params)
    return [(f"param{index}", param) for index, param in enumerate(items)]


def _block_role_map(block):
    """``(role -> [parameters], names defaulted to 'weight')`` for one block.

    ADR-0011 resolution order:

    1. the block's own declaration (``parameter_roles()`` / ``param_roles()`` /
       ``role_map()``, or a ``parameters()`` mapping);
    2. the frozen :func:`tmt3.core.param_roles.tag_parameters` contract
       (per-parameter and per-module ``param_role`` tags);
    3. a plain block that declares nothing: each parameter's own tag, else
       ``weight`` - a plain projection block has no memory/gate/router
       parameter. Every defaulted name is returned so the run records it: a
       default is never silent.
    """
    declared = _declared_block_roles(block)
    defaulted: list[str] = []
    if declared is not None:
        pairs = [
            (str(role), param)
            for role, params in declared.items()
            for param in params
        ]
    else:
        try:
            tagged = param_roles.tag_parameters(block)
        except ValueError:
            tagged = None
        if tagged is not None:
            pairs = [
                (role, param)
                for role in param_roles.ROLES
                for param in tagged[role]
            ]
        else:
            pairs = []
            for name, param in _named_block_parameters(block):
                role = getattr(param, "param_role", None)
                if role is None:
                    role = "weight"
                    defaulted.append(name)
                pairs.append((str(role), param))

    roles: dict[str, list] = {role: [] for role in param_roles.ROLES}
    seen: set[int] = set()
    for role, param in pairs:
        if role not in roles:
            raise ValueError(
                f"{type(block).__name__}: unknown parameter role {role!r}; "
                f"expected one of {param_roles.ROLES}"
            )
        if id(param) in seen:  # tied parameters are reported once
            continue
        seen.add(id(param))
        roles[role].append(param)
    return roles, defaulted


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
            if (
                x.is_cuda
                and x.dtype == torch.float32
                and not torch.is_autocast_enabled()
                and torch.is_grad_enabled()
                and (x.requires_grad or self.weight.requires_grad)
            ):
                try:
                    from tmt3.core import _triton_tmt0
                    if _triton_tmt0.triton_available():
                        return _triton_tmt0.FusedRMSNorm.apply(x, self.weight, self.eps)
                except Exception:  # noqa: BLE001, S110
                    pass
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
            # Keep the hook-visible eager path when any projection carries forward
            # hooks (e.g. LoRA/AdapterMoE adapters), matching WindowAttention._linear.
            if (
                not getattr(self.gate, "_forward_hooks", None)
                and not getattr(self.up, "_forward_hooks", None)
                and not getattr(self.down, "_forward_hooks", None)
                and x.is_cuda
                and x.dtype == torch.float32
                and not torch.is_autocast_enabled()
                and torch.is_grad_enabled()
                and (
                    x.requires_grad
                    or self.gate.weight.requires_grad
                    or self.up.weight.requires_grad
                    or self.down.weight.requires_grad
                )
            ):
                try:
                    from tmt3.core import _triton_tmt0
                    if _triton_tmt0.triton_available():
                        gate = _triton_tmt0.FusedLinearNN.apply(x, self.gate.weight)
                        up = _triton_tmt0.FusedLinearNN.apply(x, self.up.weight)
                        act = _triton_tmt0.FusedSiLUMul.apply(gate, up)
                        return _triton_tmt0.FusedLinearNN.apply(act, self.down.weight)
                except Exception:  # noqa: BLE001, S110
                    pass
            return self.down(
                torch.nn.functional.silu(self.gate(x)) * self.up(x)
            )

    class _BlockHolder(torch.nn.Module):
        """Registers a (plain) block's role-tagged parameters in the module tree.

        Roles are resolved by :func:`_block_role_map` (ADR-0011): the block's
        own declaration, then the ``param_role`` tag contract, then ``weight``
        for a plain parameter - with every defaulted name recorded on
        ``defaulted_role_names`` so the run can report it. Registering the
        parameters as real ``nn.Parameter`` attributes is what makes the whole
        arm one ``nn.Module`` for ``.to(device)``, the optimizer and checkpoint
        naming.
        """

        def __init__(self, block: Any, kind: str) -> None:
            super().__init__()
            self.block = block
            self.kind = kind
            tagged, self.defaulted_role_names = _block_role_map(block)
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

        def forward_pre_silu(self, x):
            result = self.block.forward_pre_silu(x)
            return result[0] if isinstance(result, tuple) else result

    class ArmModel(torch.nn.Module):
        """One bake-off arm: front-end + block stack + norm + tied head."""

        def __init__(self, cfg: PretrainConfig) -> None:
            super().__init__()
            n_heads = int(cfg.extras.get("n_heads", 8))
            #: Requested delta chunkwise kernel (extras['delta_kernel']).
            self.delta_kernel = str(cfg.extras.get("delta_kernel", "reference"))
            # Whether a requested FLA kernel may fall back to the reference
            # path (extras['allow_fallback']; default True = recorded fallback).
            allow_fallback = bool(cfg.extras.get("allow_fallback", True))
            self.kinds = _layer_kinds(cfg.arm, cfg.n_layers)
            self.frontend = FrontEnd(cfg.vocab, cfg.d_model)
            # The tie keeps nn.Embedding's N(0, 1) default (the head's own init
            # is discarded), which starts the arm with O(d_model) logits and an
            # fp16-overflowing backward: initialize the shared table at
            # transformer scale. Init only - shapes, counts and ops are
            # unchanged (see EMBED_INIT_STD).
            torch.nn.init.normal_(
                self.frontend.embedding.weight, mean=0.0, std=EMBED_INIT_STD
            )
            self.blocks = torch.nn.ModuleList()
            #: Pre-norm of the sequence-mixing block (norm1) and of the MLP
            #: (norm2): both residual branches read a normalized input.
            self.norms = torch.nn.ModuleList()
            self.mlp_norms = torch.nn.ModuleList()
            self.mlps = torch.nn.ModuleList()
            #: Parameters whose block declared no role and defaulted to weight.
            self.role_defaults: list[str] = []
            for index, kind in enumerate(self.kinds):
                if kind == "delta":
                    block = DeltaBlock(
                        d_model=cfg.d_model,
                        n_heads=n_heads,
                        chunk=cfg.chunk,
                        kernel=self.delta_kernel,
                        allow_fallback=allow_fallback,
                    )
                elif kind == "window":
                    block = WindowAttention(
                        d_model=cfg.d_model, n_heads=n_heads, window=cfg.window
                    )
                else:
                    block = TMT0Block(d_model=cfg.d_model, n_heads=n_heads)
                holder = _BlockHolder(block, kind)
                self.role_defaults.extend(
                    f"layers.{index}.{name}" for name in holder.defaulted_role_names
                )
                self.blocks.append(holder)
                self.norms.append(RMSNorm(cfg.d_model))
                self.mlp_norms.append(RMSNorm(cfg.d_model))
                self.mlps.append(SwiGLU(cfg.d_model, cfg.d_ff))
            self.final_norm = RMSNorm(cfg.d_model)

        def forward(self, ids):
            """Pre-norm transformer: both residual branches read a RMSNorm input.

            Norming only the MLP input is not pre-norm: the block's raw output
            then feeds the residual stream unnormalized, and with 12 layers the
            hybrid delta stream grows to ~1e5 by layer 2 and NaN by layer 12.
            """
            x = self.frontend.embed(ids)
            use_fused = False
            if (
                x.is_cuda
                and x.dtype == torch.float32
                and not torch.is_autocast_enabled()
                and not getattr(getattr(self, "moe", None), "split_layer", 0)
                and len(self.blocks) > 0
                and torch.is_grad_enabled()
                and (
                    x.requires_grad
                    or any(p.requires_grad for p in self.parameters())
                )
            ):
                try:
                    from tmt3.core import _triton_tmt0
                    use_fused = _triton_tmt0.triton_available()
                except Exception:  # noqa: BLE001
                    use_fused = False
            if use_fused:
                from tmt3.core import _triton_tmt0

                # Fuse every residual add with the following RMSNorm (and its
                # backward residual accumulation), except the very first block
                # norm which has no preceding add. TMT0 blocks also return the
                # pre-SiLU readout so SiLU is fused into that add+RMSNorm.
                use_pre_silu = all(
                    hasattr(holder.block, "forward_pre_silu")
                    for holder in self.blocks
                )
                if use_pre_silu:
                    h = self.blocks[0].forward_pre_silu(self.norms[0](x))
                    x, y = _triton_tmt0.FusedAddSiLURMSNorm.apply(
                        x, h, self.mlp_norms[0].weight, self.mlp_norms[0].eps
                    )
                else:
                    h = self.blocks[0](self.norms[0](x))
                    x, y = _triton_tmt0.FusedAddRMSNorm.apply(
                        x, h, self.mlp_norms[0].weight, self.mlp_norms[0].eps
                    )
                u = self.mlps[0](y)
                for index in range(1, len(self.blocks)):
                    x, y = _triton_tmt0.FusedAddRMSNorm.apply(
                        x, u, self.norms[index].weight, self.norms[index].eps
                    )
                    if use_pre_silu:
                        h = self.blocks[index].forward_pre_silu(y)
                        x, y = _triton_tmt0.FusedAddSiLURMSNorm.apply(
                            x, h, self.mlp_norms[index].weight, self.mlp_norms[index].eps
                        )
                    else:
                        h = self.blocks[index](y)
                        x, y = _triton_tmt0.FusedAddRMSNorm.apply(
                            x, h, self.mlp_norms[index].weight, self.mlp_norms[index].eps
                        )
                    u = self.mlps[index](y)
                _, y = _triton_tmt0.FusedAddRMSNorm.apply(
                    x, u, self.final_norm.weight, self.final_norm.eps
                )
                return self.frontend.logits(y)
            for holder, norm, mlp_norm, mlp in zip(
                self.blocks, self.norms, self.mlp_norms, self.mlps
            ):
                x = x + holder(norm(x))
                x = x + mlp(mlp_norm(x))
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


def _encode_ids(frontend: FrontEnd, payload: bytes):
    """Token ids for ``payload``; the byte front-end stays a uint8 array.

    ``byte`` is the identity front-end, so it returns ``np.frombuffer`` - a
    zero-copy uint8 view - instead of a Python list of ints: a 600 MB corpus is
    600M boxed ints (~17 GB) as a list but 600 MB as uint8. Other front-ends
    keep their list of token ids.
    """
    if getattr(frontend, "kind", "byte") == "byte":
        return np.frombuffer(payload, dtype=np.uint8)
    return frontend.encode(payload.decode("utf-8", errors="replace"))


def _packed_windows(ids: np.ndarray, seq_len: int) -> np.ndarray:
    """``[n_windows, seq_len + 1]`` packed windows, preserving the id dtype.

    A byte stream stays uint8 end to end (600M tokens ~ 600 MB); it is only
    converted to ``long`` per batch inside the training/eval loop. Tiny streams
    are tiled until one train + one val window fit.
    """
    ids = np.asarray(ids)
    if ids.size == 0:
        raise ValueError("no ids: at least one token is required")
    need = int(seq_len) + 1
    while ids.size < 2 * need:  # tiny streams: tile to fill one train + one val
        ids = np.concatenate([ids, ids])
    n_windows = int(ids.size // need)
    return ids[: n_windows * need].reshape(n_windows, need)


def _split_windows(inputs, targets, val_fraction: float = 0.1):
    """``(train_x, train_y, val_x, val_y)`` from packed ``[n_windows, seq_len]``.

    The training set is never empty: at least one window is held out for
    validation only when more than one exists. With a single window there is
    nothing to hold out, so it trains and validates on that same window (the
    degenerate case is explicit - ``inputs[:-0]`` would be ``inputs[:0]``, an
    empty training set - and eval still reports a real number, not NaN).
    """
    n_windows = int(inputs.shape[0])
    if n_windows < 1:
        raise ValueError("no windows: at least one token pair is required")
    n_val = min(max(1, int(round(n_windows * float(val_fraction)))), n_windows - 1)
    if n_val < 1:  # one window: no held-out split exists
        return inputs, targets, inputs, targets
    return inputs[:-n_val], targets[:-n_val], inputs[-n_val:], targets[-n_val:]


def _next_batch_indices(order: list[int], rng, n_train: int, batch_size: int) -> list[int]:
    """Indices of the next batch, drawn from a shuffled epoch buffer.

    ``order`` is the remaining buffer and is consumed in place; when it runs
    short it is refilled with a fresh permutation of the ``n_train`` windows.
    A training set smaller than ``batch_size`` yields a shorter batch
    (``drop_last=False`` semantics): windows are never repeated inside one
    epoch and the pop never runs past the buffer's end. The next call starts a
    new epoch once the buffer is empty.
    """
    if n_train < 1:
        raise ValueError("no training windows: nothing to sample")
    if len(order) < batch_size:
        order.extend(int(i) for i in rng.permutation(n_train))
    take = min(int(batch_size), len(order))
    return [order.pop(0) for _ in range(take)]


def _validate_config(cfg: PretrainConfig) -> None:
    if cfg.arm not in BAKEOFF_ARMS:
        raise ValueError(f"unknown arm {cfg.arm!r}; expected one of {BAKEOFF_ARMS}")
    if cfg.vocab not in VOCAB_SIZES:
        raise ValueError(f"unknown vocab {cfg.vocab!r}; expected one of {tuple(VOCAB_SIZES)}")
    if cfg.precision not in PRECISIONS:
        raise ValueError(f"unknown precision {cfg.precision!r}; expected one of {PRECISIONS}")
    delta_kernel = cfg.extras.get("delta_kernel", "reference")
    if delta_kernel not in DELTA_KERNELS:
        raise ValueError(
            f"unknown delta_kernel {delta_kernel!r}; expected one of {DELTA_KERNELS}"
        )
    for name in ("d_model", "n_layers", "d_ff", "window", "chunk", "seq_len",
                 "batch_size", "steps"):
        value = getattr(cfg, name)
        if int(value) < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    if int(cfg.seq_len) < 2:
        raise ValueError(f"seq_len must be >= 2, got {cfg.seq_len}")
    if float(cfg.lr) <= 0:
        raise ValueError(f"lr must be positive, got {cfg.lr}")


def _unwrapped(model):
    """The module behind a ``torch.compile`` wrapper (identity when eager).

    ``torch.compile`` returns an ``OptimizedModule`` whose ``named_parameters``
    are prefixed ``_orig_mod.``. Checkpoints must be written/restored under the
    unwrapped names so a compiled run and an eager run share one format and a
    compiled run can resume from an eager checkpoint (and vice versa).
    """
    return getattr(model, "_orig_mod", model)


def _default_compile_backend() -> str | None:
    """The backend torch.compile would use, when torch exposes it."""
    compiler = getattr(torch, "compiler", None)
    get_default = getattr(compiler, "get_default_backend", None)
    if not callable(get_default):
        return None
    try:
        return str(get_default())
    except Exception:  # noqa: BLE001 - informational only, never fatal
        return None


def _compile_model(model, cfg: PretrainConfig) -> tuple[Any, str | None]:
    """Wrap ``model`` in torch.compile (default mode) when requested.

    Returns ``(model, backend)``: the compiled callable (or the model itself)
    and the backend in use when known. Only the default mode is used - no
    ``max-autotune``: the probe measures compile time, not a tuned kernel
    search. ``extras['torch_compile_backend']`` exists for CPU tests
    (``backend="eager"``); production runs leave it unset.
    """
    if not bool(cfg.extras.get("torch_compile", False)):
        return model, None
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        raise RuntimeError(
            "torch_compile requested but this torch has no torch.compile"
        )
    requested = cfg.extras.get("torch_compile_backend")
    if requested:
        backend = str(requested)
        return compile_fn(model, backend=backend), backend
    return compile_fn(model), _default_compile_backend()


# ---------------------------------------------------------------------------
# the trainer
# ---------------------------------------------------------------------------


def _apply_optimizer_step(scaler, optimizer, clip: float, parameters) -> bool:
    """One clipped optimizer step; True when it ran, False when AMP skipped it.

    ``GradScaler.step`` silently skips the update when any gradient is
    non-finite (an fp16 overflow), and ``update`` then halves the scale: the
    scale is the only observable signal, so a skip is detected by comparing it
    before and after. A skipped step leaves the optimizer state untouched -
    the promotion path refuses to checkpoint an empty state instead of writing
    a non-resumable checkpoint.
    """
    if scaler is None:
        if torch.cuda.is_available():
            try:
                from tmt3.core import _triton_tmt0
                if _triton_tmt0.clipped_adamw_step(optimizer, parameters, clip):
                    return True
            except Exception:  # noqa: BLE001, S110
                pass
        torch.nn.utils.clip_grad_norm_(parameters, clip)
        optimizer.step()
        return True
    scale_before = float(scaler.get_scale())
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(parameters, clip)
    scaler.step(optimizer)
    scaler.update()
    return float(scaler.get_scale()) >= scale_before


def _resume_checkpoint_path(cfg: PretrainConfig, out_dir: Path) -> Path:
    """The checkpoint to resume from: ``resume_from``, else the newest in ``out_dir``.

    ``resume=True`` scans ``out_dir/checkpoints/*.npz`` and picks the highest
    step parsed from the tag (``...-step000123.npz``), falling back to the
    modification time for an unparsable name. An explicit ``resume_from`` is
    used as given and must exist.
    """
    if cfg.resume_from is not None:
        path = Path(cfg.resume_from)
        if not path.is_file():
            raise FileNotFoundError(f"resume_from checkpoint does not exist: {path}")
        return path
    candidates = list((out_dir / "checkpoints").glob("*.npz"))
    if not candidates:
        raise FileNotFoundError(
            f"resume requested but {out_dir / 'checkpoints'} holds no checkpoint"
        )

    def rank(path: Path) -> tuple[int, float]:
        match = re.search(r"step(\d+)", path.stem)
        return (int(match.group(1)) if match else -1, path.stat().st_mtime)

    return max(candidates, key=rank)


def _restore_resume_checkpoint(
    payload: hub.Checkpoint,
    *,
    model,
    optimizer,
    scaler,
    rng: np.random.Generator,
    order: list[int],
    n_train: int | None = None,
) -> dict[str, Any]:
    """Restore a checkpoint written by :func:`train_arm`'s promotion path.

    Restores, in order: weights, AdamW state (moments + step), GradScaler
    state, numpy RNG, torch CPU (and CUDA) RNG, the shuffled-epoch buffer
    (``order``) and the session counters. Returns the restored bookkeeping
    (``step``, ``stream_pos``, ``best_bpb``, ``optimizer_steps``,
    ``skipped_steps``, ``notes``) for :func:`train_arm`.

    Every checkpoint holds a full state, so a resume is exact: continuing a
    run split at step N reproduces the unbroken run bit-for-bit on the same
    device. A checkpoint without the trainer extras (an older/hub-only
    checkpoint) still restores the four core fields; ``notes`` records what
    could not be restored instead of pretending.
    """
    named = dict(_unwrapped(model).named_parameters())
    missing = sorted(set(named) - set(payload.params))
    unknown = sorted(set(payload.params) - set(named))
    if missing or unknown:
        raise ValueError(
            "resume checkpoint does not match this model: "
            f"missing parameters {missing[:5]}{'...' if len(missing) > 5 else ''}, "
            f"unknown parameters {unknown[:5]}{'...' if len(unknown) > 5 else ''}"
        )

    extra = payload.extra_state
    notes: list[str] = []

    # Validate data_order first, before mutating anything: a malformed order
    # must leave model weights, optimizer state, scaler, RNG and the order
    # buffer untouched.
    validated_order: list[int] | None = None
    if "data_order" in extra:
        raw_order = extra["data_order"]
        if not isinstance(raw_order, (list, tuple)):
            raise ValueError(
                "resume checkpoint data_order must be a list or tuple of integer indices"
            )
        validated_order = []
        for position, index in enumerate(raw_order):
            if isinstance(index, (bool, np.bool_)) or not isinstance(
                index, (int, np.integer)
            ):
                raise ValueError(
                    f"resume checkpoint data_order[{position}] is not an integer: "
                    f"{index!r}"
                )
            value = int(index)
            if value < 0:
                raise ValueError(
                    f"resume checkpoint data_order[{position}] = {value} is negative"
                )
            if n_train is not None and value >= n_train:
                raise ValueError(
                    f"resume checkpoint data_order[{position}] = {value} is out of "
                    f"range for {n_train} training windows"
                )
            validated_order.append(value)

    # Validate every model parameter shape before any mutation.
    prepared_params: list[tuple[Any, Any]] = []
    for name, param in named.items():
        value = torch.from_numpy(np.array(payload.params[name]))
        if tuple(value.shape) != tuple(param.shape):
            raise ValueError(
                f"resume parameter {name!r}: checkpoint shape "
                f"{tuple(value.shape)} != model shape {tuple(param.shape)}"
            )
        prepared_params.append((param, value))

    group_fused = {
        id(p): bool(group.get("fused", False))
        for group in optimizer.param_groups
        for p in group["params"]
    }
    optimizer_param_ids = {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }
    expected_state_keys = {"step", "exp_avg", "exp_avg_sq"}
    allowed_state_keys = expected_state_keys | {"max_exp_avg_sq"}
    parsed_optimizer: dict[str, dict[str, np.ndarray]] = {}
    for key, value in payload.optimizer.items():
        name, dot, state_key = key.rpartition(".")
        param = named.get(name)
        if not dot or param is None:
            raise ValueError(f"resume optimizer state {key!r} has no matching parameter")
        if id(param) not in optimizer_param_ids:
            raise ValueError(
                f"resume optimizer state {key!r} is for a parameter not in the optimizer"
            )
        if state_key not in allowed_state_keys:
            raise ValueError(
                f"resume optimizer state {key!r} has unknown state key {state_key!r}"
            )
        array = np.asarray(value)
        if (
            array.dtype == np.bool_
            or not np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.complexfloating)
        ):
            raise ValueError(
                f"resume optimizer state {key!r}: expected a real numeric array, "
                f"got dtype {array.dtype}"
            )
        if state_key == "step":
            if array.ndim != 0:
                raise ValueError(
                    f"resume optimizer state {key!r}: step must be a scalar, got "
                    f"shape {tuple(array.shape)}"
                )
        elif tuple(array.shape) != tuple(param.shape):
            raise ValueError(
                f"resume optimizer state {key!r}: checkpoint shape "
                f"{tuple(array.shape)} != model shape {tuple(param.shape)}"
            )
        parsed_optimizer.setdefault(name, {})[state_key] = array
    if not payload.optimizer:
        raise ValueError("resume checkpoint holds no optimizer state")
    optimizer_param_names: list[str] = []
    param_name_by_id = {id(param): name for name, param in named.items()}
    for group in optimizer.param_groups:
        for param in group["params"]:
            name = param_name_by_id.get(id(param))
            if name is None:
                raise ValueError(
                    "resume optimizer state: optimizer parameter is not a model parameter"
                )
            if name not in optimizer_param_names:
                optimizer_param_names.append(name)
    for name in optimizer_param_names:
        states = parsed_optimizer.get(name)
        if states is None:
            raise ValueError(
                f"resume optimizer state for parameter {name!r} is missing "
                f"{sorted(expected_state_keys)}"
            )
        missing_state = sorted(expected_state_keys - set(states))
        if missing_state:
            raise ValueError(
                f"resume optimizer state for parameter {name!r} is missing "
                f"{missing_state}"
            )
    # Stage every converted tensor before touching optimizer.state, so any
    # validation/conversion error leaves the optimizer untouched.
    staged_state: list[tuple[Any, dict[str, Any]]] = []
    for name in optimizer_param_names:
        states = parsed_optimizer[name]
        param = named[name]
        converted: dict[str, Any] = {}
        for state_key, array in states.items():
            if state_key == "step":
                # Fused AdamW requires step scalars on param.device; non-fused
                # AdamW uses a CPU float32 scalar tensor.
                step_device = (
                    param.device
                    if group_fused.get(id(param))
                    else torch.device("cpu")
                )
                converted[state_key] = torch.tensor(
                    float(array.reshape(-1)[0]), dtype=torch.float32, device=step_device
                )
            else:
                converted[state_key] = torch.from_numpy(array.copy()).to(
                    device=param.device, dtype=param.dtype
                )
        staged_state.append((param, converted))

    # Everything validated: apply weights, optimizer state, then extras.
    with torch.no_grad():
        for param, value in prepared_params:
            param.copy_(value.to(device=param.device, dtype=param.dtype))
    restored_optimizer = 0
    for param, converted in staged_state:
        target = optimizer.state.setdefault(param, {})
        for state_key, state_value in converted.items():
            target[state_key] = state_value
            restored_optimizer += 1
    if not restored_optimizer:
        raise ValueError("resume checkpoint holds no optimizer state")

    if scaler is not None and extra.get("grad_scaler"):
        scaler.load_state_dict(extra["grad_scaler"])
    elif scaler is not None:
        notes.append("GradScaler state not in checkpoint")

    rng.bit_generator.state = payload.rng_state
    if "torch_rng_cpu" in extra:
        torch.set_rng_state(
            torch.from_numpy(np.asarray(extra["torch_rng_cpu"], dtype=np.uint8))
        )
    else:
        notes.append("torch RNG state not in checkpoint")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            key = f"torch_rng_cuda_{index}"
            if key in extra:
                torch.cuda.set_rng_state(
                    torch.from_numpy(np.asarray(extra[key], dtype=np.uint8)), index
                )
    if validated_order is not None:
        order[:] = validated_order
    else:
        notes.append("data-order buffer not in checkpoint (a fresh epoch starts)")

    best_bpb = extra.get("best_bpb")
    return {
        "step": int(payload.step),
        "stream_pos": int(payload.stream_pos),
        "best_bpb": None if best_bpb is None else float(best_bpb),
        "optimizer_steps": int(extra.get("optimizer_steps", 0)),
        "skipped_steps": int(extra.get("skipped_steps", 0)),
        "notes": notes,
    }


def train_arm(
    cfg: PretrainConfig,
    data: Any,
    sync_hook: Any = None,
    ids_cache: np.ndarray | None = None,
) -> dict:
    """Train one arm and return metrics (bpb±SE, tok/s, parity, checkpoint tags).

    ``data`` is any form :func:`_as_bytes` accepts (bytes, str, path, numpy
    array, or an iterable of those). ``sync_hook`` is a
    :class:`~tmt3.train.sync_hook.SyncHook` (or a fake with ``enqueue`` +
    ``drain_at_exit``); when omitted and ``cfg.sync`` is set, the hook is
    opened for ``cfg.out_dir``. A FAILED drain at session end raises and the
    run stops.

    ``ids_cache`` is the optional already-encoded token-id stream (1-D numpy
    array): when given, ``data`` is not read or encoded again, so a caller that
    loaded the corpus once (e.g. a uint8 memmap) can chain several resume
    segments without re-reading it. For the byte front-end the ids must be
    uint8 bytes; a non-byte front-end also needs ``data`` to derive bytes per
    token for bpb.

    Gradient accumulation: ``cfg.extras["grad_accum"]`` (default 1, >= 1)
    consumes that many micro-batches of ``cfg.batch_size`` per optimizer step,
    scaling each micro-batch loss by ``1 / grad_accum`` before backward so the
    averaged gradient matches one combined batch. Every outer iteration is
    one optimizer step (LR, ``optimizer_steps``, ``skipped_steps`` and
    promotion boundaries are in optimizer-step units; ``tokens_seen`` counts
    all micro-batch tokens). ``losses``/``loss_tail`` hold the per-optimizer-
    step mean of the unscaled micro-batch losses.

    Resume: ``cfg.resume_from`` loads that checkpoint; ``cfg.resume=True``
    loads the newest checkpoint under ``out_dir/checkpoints``. Weights,
    AdamW state, GradScaler state, numpy + torch RNG, the shuffled-epoch
    buffer and the step/token counters are all restored, so a run split at
    step N and resumed reproduces the unbroken run exactly (same device,
    fp32 CPU or the same GPU). ``cfg.steps`` is the total target: resume from
    step N with ``steps > N`` to continue. Checkpoints are written only after
    a complete optimizer step, so no partial accumulation buffer persists
    across resume; use the same ``grad_accum`` for the resumed segment.

    The metrics artefact is written per arm to ``out_dir/metrics_<arm>.json``
    (the same dict is also returned), so several arms can share one output
    directory without overwriting each other's metrics.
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
    eval_batch = int(cfg.extras.get("eval_batch", 16))
    eval_max_windows = int(cfg.extras.get("eval_max_windows", 4096))
    grad_accum = int(cfg.extras.get("grad_accum", 1))
    if eval_batch < 1:
        raise ValueError(f"eval_batch must be >= 1, got {eval_batch}")
    if eval_max_windows < 1:
        raise ValueError(f"eval_max_windows must be >= 1, got {eval_max_windows}")
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")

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

    # -- §4.4 parity contracts on the assembled blocks ----------------------
    # A fixed probe batch, the real blocks, dtype-aware tolerances. A failed
    # GATED check is reported (parity_pass false), never swallowed - the
    # bake-off runner rejects the arm's eligibility on it. PRICED checks
    # (gated False: the TMT0 end-to-end gap) are recorded but never gate.
    parity = _parity_report(model, cfg, device, use_amp)
    gated_outcomes = [
        entry.get("pass") for entry in parity.values() if entry.get("gated", True)
    ]
    parity_pass = (
        None if any(outcome is None for outcome in gated_outcomes)
        else all(gated_outcomes)
    )
    parity_tol = {
        name: entry["tol"] for name, entry in parity.items() if "tol" in entry
    }

    # -- torch.compile (after parity + optimizer; default mode only) ---------
    # The optimizer was built from the eager module and keeps referencing the
    # same Parameter objects the compiled wrapper shares, so param_names and
    # optimizer state stay valid. Checkpoints use the unwrapped module.
    model, torch_compile_backend = _compile_model(model, cfg)
    if hasattr(model, "_orig_mod"):
        underlying = {id(param) for param in _unwrapped(model).parameters()}
        for group in optimizer.param_groups:
            for param in group["params"]:
                if id(param) not in underlying:
                    raise RuntimeError(
                        "torch.compile changed parameter identity: the optimizer "
                        "references a parameter the unwrapped module does not own"
                    )

    hook = sync_hook
    if hook is None and cfg.sync:
        hook = open_sync_hook(out_dir)

    # -- packed sequences ---------------------------------------------------
    frontend = model.frontend
    byte_frontend = getattr(frontend, "kind", "byte") == "byte"
    if ids_cache is not None:
        # The caller already holds the corpus ids (one load, e.g. a memmap):
        # never re-read/re-encode the payload per resume segment.
        ids = np.asarray(ids_cache)
        if ids.ndim != 1:
            raise ValueError(f"ids_cache must be 1-D, got shape {ids.shape}")
        if ids.size == 0:
            raise ValueError("ids_cache is empty: at least one token is required")
        if byte_frontend:
            bytes_per_token = 1.0  # byte front-end: exactly one token per byte
        elif data is not None:
            payload = _as_bytes(data)
            bytes_per_token = len(payload) / ids.size
        else:
            raise ValueError(
                "data is required with ids_cache for a non-byte front-end "
                "(bytes per token cannot be inferred from token ids)"
            )
        ids_source = "ids_cache"
    else:
        payload = _as_bytes(data)
        tokens = _encode_ids(frontend, payload)
        if len(tokens) == 0:
            raise ValueError("data is empty: at least one token is required")
        # Bits-per-byte needs bytes per token; the byte arm is exactly 1.
        bytes_per_token = (len(payload) / len(tokens)) if len(tokens) else 1.0
        ids = np.asarray(tokens)
        ids_source = "data"
    if byte_frontend:
        # Never upcast the byte path: 600M tokens must stay ~600 MB, not 4.8 GB.
        if ids.dtype != np.uint8:
            if ids.dtype.kind not in "iu" or int(ids.min()) < 0 or int(ids.max()) > 255:
                raise ValueError("byte front-end ids must be integers in [0, 255]")
            ids = ids.astype(np.uint8)
    else:
        ids = np.asarray(ids, dtype=np.int64)
    windows = torch.from_numpy(_packed_windows(ids, seq_len).copy())
    inputs, targets = windows[:, :-1], windows[:, 1:]
    train_x, train_y, val_x, val_y = _split_windows(inputs, targets, val_fraction)
    n_train = int(train_x.shape[0])

    order: list[int] = []

    def next_batch():
        idx = _next_batch_indices(order, rng, n_train, batch_size)
        return train_x[idx].to(device), train_y[idx].to(device)

    # -- loss / eval --------------------------------------------------------
    def forward_loss(x, y):
        x, y = x.long(), y.long()  # byte windows stay uint8 until the batch
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(x)
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )

    def eval_indices(n_windows: int) -> tuple[list[int], int]:
        """Deterministic stride subsample of the val windows (bounded pass).

        One window at a time is ~0.4 s, so ~5,900 val windows would be ~40 min
        per promotion. Every ``stride``-th window from 0 keeps the estimate
        representative and bounds one eval to ~1-3 min; ``eval_windows_used`` /
        ``eval_windows_total`` are recorded so a subsampled number is never
        silent.
        """
        stride = max(1, math.ceil(n_windows / eval_max_windows))
        return list(range(0, n_windows, stride))[:eval_max_windows], stride

    #: Per-promotion eval facts (batch size, windows used/total, stride).
    eval_history: dict[int, dict] = {}

    def eval_metrics(step: int):
        model.eval()
        n_val = int(val_x.shape[0])
        indices, stride = eval_indices(n_val)
        losses: list[float] = []
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            for start in range(0, len(indices), eval_batch):
                chunk = indices[start : start + eval_batch]
                x = val_x[chunk].to(device).long()
                y = val_y[chunk].to(device).long()
                logits = model(x)
                per_token = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="none",
                )
                # [B, seq] -> one CE per window: the same per-window mean the
                # one-at-a-time loop computed, so mean/SE semantics are unchanged.
                losses.extend(
                    float(value)
                    for value in per_token.reshape(len(chunk), seq_len).mean(dim=1)
                )
        model.train()
        val_loss = float(np.mean(losses))
        spread = (
            float(np.std(losses, ddof=1) / math.sqrt(len(losses)))
            if len(losses) > 1
            else 0.0
        )
        to_bpb = 1.0 / (_LN2 * bytes_per_token)
        eval_history[int(step)] = {
            "batch": eval_batch,
            "max_windows": eval_max_windows,
            "windows_used": len(losses),
            "windows_total": n_val,
            "stride": stride,
            "subsampled": len(losses) < n_val,
        }
        return val_loss, val_loss * to_bpb, spread * to_bpb

    # -- promotions + checkpoint sync --------------------------------------
    checkpoints: list[str] = []
    last_manifest = None
    best_bpb: float | None = None
    tokens_seen = 0

    def optimizer_state() -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {}
        populated: set[str] = set()
        for group in optimizer.param_groups:
            for param in group["params"]:
                name = param_names[id(param)]
                for key, value in optimizer.state.get(param, {}).items():
                    if torch.is_tensor(value):
                        state[f"{name}.{key}"] = value.detach().cpu().numpy()
                    else:
                        state[f"{name}.{key}"] = np.asarray(value)
                    populated.add(name)
        if state:
            # AdamW creates state lazily, so a parameter that never received a
            # gradient has no entry. Record its zero initial state (the same
            # state a lazy first step would create, at step 0) so every
            # optimizer parameter has a complete entry for strict resumes.
            for group in optimizer.param_groups:
                for param in group["params"]:
                    name = param_names[id(param)]
                    if name in populated:
                        continue
                    zeros = np.zeros_like(param.detach().cpu().numpy())
                    state[f"{name}.step"] = np.asarray(0.0, dtype=np.float32)
                    state[f"{name}.exp_avg"] = zeros
                    state[f"{name}.exp_avg_sq"] = zeros.copy()
        return state

    def promote(step: int, *, final: bool):
        nonlocal last_manifest, best_bpb
        state = optimizer_state()
        if not state:
            reason = (
                f"GradScaler skipped every step so far "
                f"({skipped_steps} skipped, scale={float(scaler.get_scale()):g})"
                if scaler is not None
                else f"optimizer.step() never ran over {step} step(s)"
            )
            raise RuntimeError(
                f"cannot checkpoint {cfg.arm} at step {step}: the optimizer has no "
                f"state ({reason}). A checkpoint without optimizer state is not "
                "resumable; refusing to write it."
            )
        val_loss, bpb, bpb_se = eval_metrics(step)
        # RETAIN is a CL-ruler quantity: not measured during pretraining, so
        # it stays None (UNMEASURED is never a pass). NO-REGRESSION is measured
        # against the best bpb seen so far in this session.
        no_regression = None if best_bpb is None else bpb <= best_bpb * (1.0 + tolerance)
        if best_bpb is None or bpb < best_bpb:
            best_bpb = bpb
        tag = f"{cfg.arm}-final-step{step:06d}" if final else f"{cfg.arm}-step{step:06d}"
        path = out_dir / "checkpoints" / f"{tag}.npz"
        # Everything a resume needs beyond the four core fields: torch RNG
        # (CPU + each CUDA device), GradScaler, the shuffled-epoch buffer and
        # the session counters. The numpy RNG, weights, optimizer and stream
        # position are the checkpoint's core fields.
        extra_state: dict[str, Any] = {
            "torch_rng_cpu": torch.get_rng_state().numpy(),
            "data_order": list(order),
            "best_bpb": best_bpb,
            "optimizer_steps": optimizer_steps,
            "skipped_steps": skipped_steps,
        }
        if scaler is not None:
            extra_state["grad_scaler"] = scaler.state_dict()
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                extra_state[f"torch_rng_cuda_{index}"] = (
                    torch.cuda.get_rng_state(index).cpu().numpy()
                )
        hub.save_checkpoint(
            path,
            params={
                name: p.detach().cpu().numpy()
                for name, p in _unwrapped(model).named_parameters()
            },
            optimizer=state,
            rng=rng,
            stream_pos=tokens_seen,
            step=step,
            extra_state=extra_state,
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
    start_step = 0
    start_tokens = 0
    resumed_from: str | None = None
    resume_notes: list[str] = []
    losses: list[float] = []
    optimizer_steps = 0
    skipped_steps = 0
    if cfg.resume or cfg.resume_from is not None:
        resume_path = _resume_checkpoint_path(cfg, out_dir)
        restored = _restore_resume_checkpoint(
            hub.load_checkpoint(resume_path),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            rng=rng,
            order=order,
            n_train=n_train,
        )
        start_step = restored["step"]
        start_tokens = restored["stream_pos"]
        tokens_seen = start_tokens
        best_bpb = restored["best_bpb"]
        optimizer_steps = restored["optimizer_steps"]
        skipped_steps = restored["skipped_steps"]
        resume_notes = restored["notes"]
        resumed_from = str(resume_path)
        if start_step >= steps:
            raise ValueError(
                f"resume checkpoint {resume_path} is already at step {start_step}; "
                f"set steps > {start_step} to continue training"
            )
        model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    for step in range(start_step + 1, steps + 1):
        step_loss = 0.0
        step_tokens = 0
        for _ in range(grad_accum):
            x, y = next_batch()
            loss = forward_loss(x, y)
            backward_loss = loss if grad_accum == 1 else loss / grad_accum
            if scaler is not None:
                scaler.scale(backward_loss).backward()
            else:
                backward_loss.backward()
            step_loss += float(loss.detach())
            step_tokens += int(x.numel())
        if _apply_optimizer_step(scaler, optimizer, clip, model.parameters()):
            optimizer_steps += 1
        else:
            skipped_steps += 1
        optimizer.zero_grad(set_to_none=True)
        losses.append(step_loss / grad_accum)
        tokens_seen += step_tokens
        if promote_every and step % promote_every == 0 and step < steps:
            promote(step, final=False)
    elapsed = time.perf_counter() - started

    val_loss, bpb, bpb_se = promote(steps, final=True)
    final_eval = eval_history.get(int(steps), {})
    metrics = {
        "arm": cfg.arm,
        "seed": seed,
        "steps": steps,
        "tokens": tokens_seen,
        "loss": losses[-1],
        "loss_tail": losses[-10:],
        "optimizer_steps": optimizer_steps,
        "skipped_steps": skipped_steps,
        "grad_accum": grad_accum,
        "val_loss": val_loss,
        "bpb": bpb,
        "bpb_se": bpb_se,
        "ids_source": ids_source,
        "eval": {
            "batch": eval_batch,
            "max_windows": eval_max_windows,
            "windows_used": final_eval.get("windows_used"),
            "windows_total": final_eval.get("windows_total"),
            "stride": final_eval.get("stride"),
            "subsampled": final_eval.get("subsampled"),
            "per_promotion": {str(step): info for step, info in eval_history.items()},
            "val_domain": "IN-DOMAIN held-out packed windows of the training stream",
            "subsample_rule": (
                "deterministic stride: every ceil(n_windows / max_windows)-th "
                "window from 0, capped at max_windows"
            ),
        },
        "eval_windows_used": final_eval.get("windows_used"),
        "eval_windows_total": final_eval.get("windows_total"),
        "tok_per_s": (
            (tokens_seen - start_tokens) / elapsed if elapsed > 0 else float("inf")
        ),
        "precision": cfg.precision,
        "device": str(device),
        "bytes_per_token": bytes_per_token,
        "parity": parity,
        "parity_tol": parity_tol,
        "parity_pass": parity_pass,
        "delta_kernel": _delta_kernel_report(_unwrapped(model)),
        "torch_compile": bool(cfg.extras.get("torch_compile", False)),
        "torch_compile_backend": torch_compile_backend,
        "checkpoints": checkpoints,
        "final_manifest": None if last_manifest is None else last_manifest.to_dict(),
        "resumed_from": resumed_from,
        "resume_step": start_step,
        "resume_notes": resume_notes,
        "parameter_roles": {
            role: len(params) for role, params in params_by_role.items() if params
        },
        "parameter_role_defaults": list(_unwrapped(model).role_defaults),
    }
    (out_dir / f"metrics_{cfg.arm}.json").write_text(
        json.dumps(_strict_json(metrics), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if hook is not None:
        # Session end: a FAILED drain raises SyncFailedError - stop loudly.
        hook.drain_at_exit()
    return metrics
