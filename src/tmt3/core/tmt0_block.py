"""Fixed-TMT0 block arm (frozen interface).

Reference: unified plan §4.1 alternatives + §1.1 - previous layer feeds state
(fixes the parallel-over-raw-embedding flaw), log-spaced multi-timescale decay
init (F2), decay logits wd-exempt (F3). Trace-vs-BPTT parity is reported split
within-layer / end-to-end (F7). Implemented in Phase 2 Wave 1 (W-C3).

One fixed-TMT0 (recurrent trace unit) layer, ported from the fork's RTU:

    a       = sigmoid(decay)                 per-dim retention, (d_model,)
    s_t     = a * s_{t-1} + x_t              the state integrates THIS block's
                                            input x -- the PREVIOUS layer's
                                            output -- not a shared raw
                                            embedding (unified plan §1.1)
    out_t   = silu(LN(s_t) W^T)              readout delta; the caller owns the
                                            residual (x + out_t)

The readout is the fork's (LayerNorm + linear + SiLU), kept faithful on purpose:
this arm is the fork's mechanism with the §1.1 wiring fix, so the bake-off
compares like with like. The fork's layer returns ``x_in + y``; here the
residual lives in the ArmModel/decode sandwich (``x = x + block(norm(x))``),
exactly like the window and delta blocks, so the arm still applies it once.
Returning it from this block as well would add the normalized input to the
residual stream a second time (``x + norm(x) + y``) - not the fork's
``x_in + y``, and it inflates the stream at init (step-0 CE 6.35 vs ~5.58 for
the other arms).

Decay init (F2): half-lives are log-spaced from the smallest to the largest
entry of ``halflives`` across ``d_model`` dims (a geometric grid), then mapped
to logits through ``sigma = 0.5 ** (1 / h)``, ``logit = ln(sigma / (1 - sigma))``.
The fork measured the incumbent's half-lives bunched in [0.92, 1.09] bytes; the
prior gives this block the whole 1 B .. 128 B range at init, and the structure
is given, never hoped for.

Trace (F7): :meth:`TMT0Block.forward` is the full-BPTT reference (the graph is
kept across time). :meth:`TMT0Block.trace` cuts the state path at every step -
the readout sees ``s_t``, but ``s_t`` does not see ``s_{t-1}`` in the graph - and
carries the decay gradient in the eligibility trace

    dt_t = a * dt_{t-1} + a * (1 - a) * s_{t-1}

which is exactly ``(da/ddecay) * ds_t/da``. With ``dlds_t`` the readout-only
state gradient, ``sum_t dlds_t * dt_t = (da/ddecay) * sum_t dlds_t * ds_t/da =
(da/ddecay) * dL/da``: exact WITHIN a layer. Across layers the chain through a
later block's state is not rebuilt - that end-to-end gap is the priced
trade-off F7 asks to measure, not a bug (the gate reports both numbers).

Parameter roles (F3, ADR-0011): every parameter is tagged with ``param_role``
from :data:`tmt3.core.param_roles.ROLES` at construction; :meth:`param_roles`
returns the ``role -> [parameters]`` mapping the optimizer API consumes
(:meth:`parameter_roles` is a kept alias with identical output). The decay
logits are role ``decay`` (weight-decay exempt); the readout and norm affine
parameters are role ``weight``.

Precision: the recurrence runs in FP32 even under AMP (unified plan §5
precision matrix; FP64 is kept when ``x`` is FP64, for parity/gradcheck runs) and
the readout follows it. ``n_heads`` is accepted for interface uniformity: TMT0
decay is per-dimension (the fork's RTU has no head split), so it does not change
the recurrence.

Input convention: ``x`` is ``[B, T, d_model]`` (or ``[B, d_model]`` for one
step); the state is ``TMT0State(s=[B, d_model])``. torch is optional - importing
this module never fails without it, but instantiating the block needs torch (or
``$TMT_TORCH_SITE`` pointing at an offline CPU build, as the tests do).
"""

from __future__ import annotations

import math
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

from tmt3.core.param_roles import ROLES

#: Log-spaced half-life init in bytes (F2: structure at init, never hoped for).
DEFAULT_HALFLIVES = (1, 2, 4, 8, 16, 32, 64, 128)

#: LayerNorm epsilon of the fork's RTU readout.
LAYER_NORM_EPS = 1e-5


# ---------------------------------------------------------------------------
# optional torch (same resolution rule as the tracer / bench_kernel)
# ---------------------------------------------------------------------------
def _load_torch():
    """Import torch, falling back to the offline CPU build at $TMT_TORCH_SITE."""
    try:
        import torch  # noqa: F401  (re-imported below for the return value)
        return sys.modules["torch"]
    except ImportError:
        pass
    site = os.environ.get("TMT_TORCH_SITE")
    if not site:
        return None
    if site not in sys.path:
        sys.path.append(site)
    try:
        import torch
        return torch
    except ImportError:
        return None


#: The torch module (or None): this module imports cleanly without it.
torch = _load_torch()


def _require_torch():
    if torch is None:
        raise RuntimeError(
            "TMT0Block needs torch; install it or point TMT_TORCH_SITE at the "
            "offline CPU build"
        )
    return torch


def _autocast_off(device):
    """Keep the FP32 readout in FP32 even under an outer AMP autocast region.

    Without this the readout matmul is autocast-eligible: every timestep casts
    the FP32 ``[d_model, d_model]`` weight to FP16 and autograd keeps each cast
    for the backward pass (≈9.4 GiB at 12 layers x 1024 steps x 640 dims).
    """
    t = _require_torch()
    autocast = getattr(t, "autocast", None)
    if autocast is None or device is None:
        return nullcontext()
    try:
        return autocast(device_type=device.type, enabled=False)
    except (TypeError, RuntimeError):
        return nullcontext()


def _autocast_active(device):
    """True when torch autocast is active for ``device`` (CPU or CUDA)."""
    t = _require_torch()
    try:
        return bool(t.is_autocast_enabled(device.type))
    except Exception:  # noqa: BLE001
        try:
            return bool(t.is_autocast_enabled())
        except Exception:  # noqa: BLE001
            return False


def _t4_class(tensor) -> bool:
    """True for CUDA tensors on the T4/Turing Tensor-Core class (sm_75+)."""
    t = _require_torch()
    if not tensor.is_cuda:
        return False
    try:
        return tuple(t.cuda.get_device_capability(tensor.device)) >= (7, 5)
    except Exception:  # noqa: BLE001
        return False


def _t4_amp(tensor) -> bool:
    """True in the T4-class regime: sm_75+ CUDA tensor under active autocast.

    That is where FP16 Tensor Cores exist and the Pascal FP32 fast paths are
    pure overhead: the recurrence/readout still run in FP32, but the Triton
    fused-LN / NN-GEMM + transpose path no longer pays off against ATen LN
    and cuBLAS NT SGEMM.
    """
    return _t4_class(tensor) and _autocast_active(tensor.device)


def _linear_scan_forward(x, a, s0):
    """Solve ``s_t = a * s_{t-1} + x_t`` (``s_{-1} = s0``) for all t.

    ``x`` is ``[B, T, D]``, ``a`` is ``[D]``, ``s0`` is ``[B, D]``. Uses a
    Hillis-Steele doubling scan (O(T log T) elementwise work, O(log T) kernel
    launches) instead of a Python per-timestep loop. Runs without autograd; the
    custom Function below supplies the exact reverse scan for gradients.
    """
    t = x.shape[1]
    y = x.clone()
    if s0 is not None:
        y[:, 0] = y[:, 0] + a * s0
    shift = 1
    scale = a
    while shift < t:
        y[:, shift:] = y[:, shift:] + scale * y[:, :-shift]
        shift *= 2
        if shift < t:
            scale = scale * scale
    return y


if torch is not None:

    class _ReadoutLinear(torch.autograd.Function):
        """FP32 readout GEMM ``x @ W.T`` with an explicitly FP32 backward.

        Same math and dtypes as ``torch.mm(h, W.t())`` but the backward runs
        inside ``_autocast_off``: torch.compile's
        ``backward_pass_autocast='same_as_forward'`` would otherwise autocast
        the saved-FP32 GEMMs to FP16 in the traced backward, while eager (the
        reference) runs them in FP32.
        """

        @staticmethod
        def forward(ctx, x, weight):
            ctx.save_for_backward(x, weight)
            ctx.x_shape = tuple(x.shape)
            with _autocast_off(x.device):
                return torch.mm(x.reshape(-1, x.shape[-1]), weight.t()).reshape(
                    ctx.x_shape
                )

        @staticmethod
        def backward(ctx, grad_out):
            x, weight = ctx.saved_tensors
            go2 = grad_out.reshape(-1, grad_out.shape[-1])
            x2 = x.reshape(-1, x.shape[-1])
            with _autocast_off(grad_out.device):
                gx = torch.mm(go2, weight)
                gw = torch.mm(go2.t(), x2)
            return gx.reshape(ctx.x_shape), gw

    class _TMT0Scan(torch.autograd.Function):
        """Exact linear recurrence with an explicit reverse-scan backward."""

        @staticmethod
        def forward(ctx, x, a, s0):
            with _autocast_off(x.device):
                y = _linear_scan_forward(x, a, s0)
            ctx.save_for_backward(y, a, s0)
            return y

        @staticmethod
        def backward(ctx, grad_y):
            y, a, s0 = ctx.saved_tensors
            with _autocast_off(grad_y.device):
                rev = torch.flip(grad_y, dims=[1])
                q = torch.flip(_linear_scan_forward(rev, a, None), dims=[1])
                dx = q
                da = (q[:, 0] * s0).sum(dim=0)
                if y.shape[1] > 1:
                    da = da + (q[:, 1:] * y[:, :-1]).sum(dim=(0, 1))
                ds0 = a * q[:, 0]
            return dx, da, ds0

    class _TMT0ScanTriton(torch.autograd.Function):
        """Exact linear recurrence via the optional fused Triton kernels."""

        @staticmethod
        def forward(ctx, x, a, s0):
            from tmt3.core import _triton_tmt0

            y = _triton_tmt0.scan_forward(x, a, s0)
            ctx.save_for_backward(y, a, s0)
            ctx.x_dtype = x.dtype
            return y

        @staticmethod
        def backward(ctx, grad_y):
            from tmt3.core import _triton_tmt0

            y, a, s0 = ctx.saved_tensors
            dx, da, ds0 = _triton_tmt0.scan_backward(
                grad_y, y, a, s0, dx_dtype=ctx.x_dtype
            )
            return dx, da, ds0

    def _use_triton_scan(x) -> bool:
        if not x.is_cuda:
            return False
        # FP16 state I/O is a T4/Turing win only; Pascal (sm_61) keeps FP32.
        ok_dtype = x.dtype == torch.float32 or (
            x.dtype == torch.float16 and _t4_class(x)
        )
        if not ok_dtype:
            return False
        try:
            from tmt3.core import _triton_tmt0
            return _triton_tmt0.triton_available()
        except Exception:  # noqa: BLE001
            return False

    def _linear_scan(x, a, s0):
        if _use_triton_scan(x):
            return _TMT0ScanTriton.apply(x.contiguous(), a.contiguous(), s0.contiguous())
        return _TMT0Scan.apply(x, a, s0)


# ---------------------------------------------------------------------------
# F2: log-spaced multi-timescale init
# ---------------------------------------------------------------------------
def half_life_grid(d_model: int, halflives=DEFAULT_HALFLIVES) -> list[float]:
    """The F2 init as half-lives in bytes: a geometric grid of length ``d_model``.

    ``halflives`` is the timescale prior. When it has exactly ``d_model``
    entries they are honoured verbatim; otherwise the grid is
    ``geomspace(min(halflives), max(halflives), d_model)`` - by default
    ``DEFAULT_HALFLIVES`` spans 1 B .. 128 B (eight per octave). Pure Python:
    no torch needed to inspect the prior.
    """
    values = [float(h) for h in halflives]
    if not values:
        raise ValueError("halflives must not be empty")
    if any(not math.isfinite(h) or h <= 0 for h in values):
        raise ValueError(f"halflives must be positive finite numbers, got {halflives!r}")
    d_model = int(d_model)
    if d_model <= 0:
        raise ValueError(f"d_model must be positive, got {d_model!r}")
    if len(values) == d_model:
        return values
    lo, hi = min(values), max(values)
    if len(values) == 1 or lo == hi or d_model == 1:
        return [lo] * d_model
    ratio = (hi / lo) ** (1.0 / (d_model - 1))
    return [lo * ratio**i for i in range(d_model)]


def halflife_logits(d_model: int, halflives=DEFAULT_HALFLIVES):
    """The F2 init as pre-sigmoid decay logits, shape ``(d_model,)``.

    ``h`` bytes of half-life means retention ``sigma = 0.5 ** (1 / h)`` per
    byte, i.e. logit ``ln(sigma / (1 - sigma))``.
    """
    torch = _require_torch()
    h = torch.tensor(half_life_grid(d_model, halflives), dtype=torch.float32)
    sigma = torch.exp(-math.log(2.0) / h)
    return torch.log(sigma / (1.0 - sigma))


# ---------------------------------------------------------------------------
# state + trace containers
# ---------------------------------------------------------------------------
@dataclass
class TMT0State:
    """Recurrent state of one TMT0 layer: per-(batch, dim), FP32 in training."""

    s: Any = None  # [B, d_model] float32


@dataclass
class TraceResult:
    """Output of :meth:`TMT0Block.trace` for the trace-vs-BPTT parity contract.

    ``out``/``new_state`` are the same quantities :meth:`TMT0Block.forward`
    returns, so ``out, state = block.trace(x)`` works. ``decaytrace`` is the
    per-step eligibility trace ``dt_t`` and ``a`` the retention it was built
    from. :meth:`backward` turns an incoming ``dL/dout`` into trace-based
    gradients: the only gradient the trace carries across time is the decay
    one, everything else is the local (exact) autograd path.
    """

    out: Any
    new_state: TMT0State
    decaytrace: list
    a: Any
    _out3: Any = None
    _x: Any = None
    _states: list = field(default_factory=list)
    _block: Any = None

    def __iter__(self):
        yield self.out
        yield self.new_state

    def backward(self, grad_out: Any) -> dict[str, Any]:
        """Trace-based backward for an incoming ``dL/dout``.

        Returns ``{"x", "decay", "W", "ln_g", "ln_b"}``: ``decay`` is the
        eligibility-trace gradient, the rest is ordinary local autograd.
        ``x`` is None when the block input did not require grad.
        """
        torch = _require_torch()
        if not isinstance(grad_out, torch.Tensor) or grad_out.shape != self.out.shape:
            raise ValueError(
                f"grad_out must be a tensor shaped like out {tuple(self.out.shape)}"
            )
        grad3 = grad_out.reshape(self._out3.shape)
        block = self._block
        inputs = [block.W, block.ln_g, block.ln_b, *self._states]
        has_x = self._x is not None and self._x.requires_grad
        if has_x:
            inputs.append(self._x)
        grads = torch.autograd.grad(self._out3, inputs, grad3, retain_graph=True)
        dstate = grads[3:3 + len(self._states)]
        terms = [(ds * dt).sum(dim=0) for ds, dt in zip(dstate, self.decaytrace)]
        ddecay = torch.stack(terms).sum(dim=0) if terms else torch.zeros_like(block.decay)
        return {
            "x": grads[-1] if has_x else None,
            "decay": ddecay,
            "W": grads[0],
            "ln_g": grads[1],
            "ln_b": grads[2],
        }


# ---------------------------------------------------------------------------
# the block
# ---------------------------------------------------------------------------
class TMT0Block:
    """One fixed-TMT0 layer: ``s_t = a*s_{t-1} + x_t``, ``out = silu(LN(s) W^T)``.

    The readout is the sublayer delta: the caller (``ArmModel``/``decode``)
    owns the single residual ``x + out``, the same convention as the window
    and delta blocks. ``x`` is the previous layer's output (unified plan
    §1.1); ``a = sigmoid(decay)`` is per-dimension and log-spaced at init (F2).
    See the module docstring for the trace contract and the parameter-role
    tags.
    """

    #: parameter name -> role in the §4.4 taxonomy (F3).
    PARAM_ROLE_TAGS = {"W": "weight", "ln_g": "weight", "ln_b": "weight", "decay": "decay"}

    def __init__(self, d_model: int = 640, n_heads: int = 8, halflives=DEFAULT_HALFLIVES) -> None:
        torch = _require_torch()
        if int(d_model) <= 0:
            raise ValueError(f"d_model must be positive, got {d_model!r}")
        if int(n_heads) <= 0:
            raise ValueError(f"n_heads must be positive, got {n_heads!r}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)  # interface uniformity; TMT0 decay is per-dim
        self.halflives = tuple(halflives)
        lim = 1.0 / math.sqrt(self.d_model)
        self.W = torch.nn.Parameter(torch.empty(self.d_model, self.d_model).uniform_(-lim, lim))
        self.ln_g = torch.nn.Parameter(torch.ones(self.d_model))
        self.ln_b = torch.nn.Parameter(torch.zeros(self.d_model))
        self.decay = torch.nn.Parameter(halflife_logits(self.d_model, halflives))
        self._tag_parameters()

    def __repr__(self) -> str:
        return (
            f"TMT0Block(d_model={self.d_model}, n_heads={self.n_heads}, "
            f"halflives={self.halflives})"
        )

    # -- parameter-role taxonomy (F3) ---------------------------------------
    def _tag_parameters(self) -> None:
        for name, role in self.PARAM_ROLE_TAGS.items():
            if role not in ROLES:
                raise ValueError(f"role {role!r} of {name} is not in {ROLES}")
            setattr(getattr(self, name), "param_role", role)

    def param_roles(self) -> dict[str, list]:
        """role -> [parameters] covering EVERY parameter (ADR-0011).

        Roles come from :attr:`PARAM_ROLE_TAGS`; a parameter attribute missing
        from the map raises the named untagged-parameter error - there is no
        ``weight`` default. Every role of :data:`tmt3.core.param_roles.ROLES`
        is a key (empty list when unused).
        """
        roles = {role: [] for role in ROLES}
        for name, value in vars(self).items():
            if not isinstance(value, torch.nn.Parameter):
                continue
            role = self.PARAM_ROLE_TAGS.get(name)
            if role not in roles:
                raise ValueError(
                    f"untagged parameter {name!r} of {type(self).__name__}: "
                    f"set its role in PARAM_ROLE_TAGS to one of {ROLES}"
                )
            roles[role].append(value)
        declared = sum(len(params) for params in roles.values())
        if declared != len(self.parameters()):
            raise ValueError(
                f"{type(self).__name__}.param_roles() covers {declared} of "
                f"{len(self.parameters())} parameters; every parameter must be declared"
            )
        return roles

    def parameter_roles(self) -> dict[str, list]:
        """Alias of :meth:`param_roles` (kept for the frozen trainer contract).

        Identical output: the same roles, the same parameters, in the same
        order. New code should call :meth:`param_roles`.
        """
        return self.param_roles()

    def parameters(self) -> list:
        """All parameters, deterministic order (W, ln_g, ln_b, decay)."""
        return [self.W, self.ln_g, self.ln_b, self.decay]

    # -- F2 introspection ----------------------------------------------------
    def half_lives(self):
        """Half-life in bytes recovered from the decay logits, ``(d_model,)``."""
        torch = _require_torch()
        a = torch.sigmoid(self.decay.detach()).clamp(1e-12, 1.0 - 1e-12)
        return math.log(2.0) / -torch.log(a)

    # -- state ---------------------------------------------------------------
    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> TMT0State:
        torch = _require_torch()
        s = torch.zeros((int(batch), self.d_model), device=device,
                        dtype=dtype if dtype is not None else torch.float32)
        return TMT0State(s)

    def _as_btd(self, x):
        torch = _require_torch()
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dim() == 2:
            x, squeeze = x.unsqueeze(1), True
        elif x.dim() == 3:
            squeeze = False
        else:
            raise ValueError(f"x must be [B,T,D] or [B,D], got {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(f"x last dim {x.shape[-1]} != d_model {self.d_model}")
        if not x.is_floating_point():
            raise TypeError(f"x must be floating point, got {x.dtype}")
        return x, squeeze

    @staticmethod
    def _compute_dtype(x):
        # FP32 recurrence even under AMP (unified plan §5); FP64 for parity runs.
        torch = _require_torch()
        return torch.float64 if x.dtype == torch.float64 else torch.float32

    def _state_tensor(self, state: Any, x3, compute: Any):
        torch = _require_torch()
        s = state.s if isinstance(state, TMT0State) else state
        if s is None:
            return x3.new_zeros((x3.shape[0], self.d_model), dtype=compute)
        if not isinstance(s, torch.Tensor):
            raise TypeError(
                f"state must be TMT0State, a tensor or None, got {type(state).__name__}"
            )
        if s.shape != (x3.shape[0], self.d_model):
            raise ValueError(f"state shape {tuple(s.shape)} != {(x3.shape[0], self.d_model)}")
        return s.to(compute)

    def _readout(self, s, W, ln_g, ln_b, apply_silu=True):
        torch = _require_torch()
        t4 = _t4_amp(s)
        h = None
        # T4 AMP: ATen layer_norm beats the Triton fused LN (fwd -10 ms net).
        if (
            s.is_cuda
            and s.dtype == torch.float32
            and not t4
            and torch.is_grad_enabled()
            and (s.requires_grad or ln_g.requires_grad or ln_b.requires_grad)
        ):
            try:
                from tmt3.core import _triton_tmt0
                if _triton_tmt0.triton_available():
                    h = _triton_tmt0.FusedLayerNorm.apply(
                        s, ln_g, ln_b, LAYER_NORM_EPS
                    )
            except Exception:  # noqa: BLE001
                h = None
        if h is None:
            h = torch.nn.functional.layer_norm(
                s, (self.d_model,), ln_g, ln_b, LAYER_NORM_EPS
            )
        with _autocast_off(s.device):
            z = None
            if h.is_cuda and h.dtype == torch.float32:
                if t4:
                    # T4 AMP: cuBLAS NT SGEMM without the Triton transpose,
                    # with an explicitly FP32 backward (_ReadoutLinear).
                    z = _ReadoutLinear.apply(h, W)
                else:
                    try:
                        from tmt3.core import _triton_tmt0
                        if (
                            torch.is_grad_enabled()
                            and (h.requires_grad or W.requires_grad)
                            and _triton_tmt0.triton_available()
                        ):
                            z = _triton_tmt0.FusedLinearNN.apply(h, W)
                    except Exception:  # noqa: BLE001
                        z = None
            if z is None:
                z = torch.mm(h.reshape(-1, self.d_model), W.t()).reshape_as(h)
        if not apply_silu:
            return z
        # Fused SiLU kernel (one forward + one backward kernel) instead of
        # separate sigmoid + mul kernels; mathematically z * sigmoid(z).
        return torch.nn.functional.silu(z)

    # -- forward (full BPTT reference) ---------------------------------------
    def forward(self, x, state: Any = None):
        """Returns (out, new_state).

        Full-BPTT reference forward: the graph is kept across time. ``x`` is
        ``[B,T,D]`` or ``[B,D]``; ``state`` is a :class:`TMT0State`, a raw
        ``[B,D]`` tensor, or None (zeros). The state integrates ``x`` itself -
        the previous layer's output - which is the §1.1 fix.

        The recurrence and readout are vectorized across time: the state scan
        runs as O(log T) doublings (exact linear recurrence, custom reverse
        scan backward) and the readout is one layer-norm + GEMM over all
        ``[B, T, D]`` states, instead of T per-timestep launches per layer.
        """
        torch = _require_torch()
        x3, squeeze = self._as_btd(x)
        compute = self._compute_dtype(x3)
        W, ln_g, ln_b = (p.to(compute) for p in (self.W, self.ln_g, self.ln_b))
        a = torch.sigmoid(self.decay.to(compute))
        s0 = self._state_tensor(state, x3, compute)
        scan_in = x3 if _use_triton_scan(x3) else x3.to(compute)
        states = _linear_scan(scan_in, a, s0)
        if x3.device.type == "cpu":
            # CPU keeps the per-step readout contract (one saved FP32 weight
            # operand per step, bitwise identical under autocast) while still
            # using the vectorized scan for the states themselves.
            outs = []
            for t in range(x3.shape[1]):
                outs.append(
                    self._readout(states[:, t, :], W, ln_g, ln_b).to(x3.dtype)
                )
            out = torch.stack(outs, dim=1)
        else:
            out = self._readout(states, W, ln_g, ln_b).to(x3.dtype)
        return (out.squeeze(1) if squeeze else out), TMT0State(states[:, -1])

    def forward_pre_silu(self, x):
        """Raw readout pre-activation ``z`` for fused add+SiLU+RMSNorm.

        Returns the same ``(out, state)`` tuple shape as :meth:`forward`, but
        ``out`` is the pre-SiLU readout tensor; the caller applies SiLU fused
        into the following residual-add + RMSNorm.
        """
        torch = _require_torch()
        x3, squeeze = self._as_btd(x)
        compute = self._compute_dtype(x3)
        W, ln_g, ln_b = (p.to(compute) for p in (self.W, self.ln_g, self.ln_b))
        a = torch.sigmoid(self.decay.to(compute))
        s0 = self._state_tensor(None, x3, compute)
        scan_in = x3 if _use_triton_scan(x3) else x3.to(compute)
        states = _linear_scan(scan_in, a, s0)
        z = self._readout(states, W, ln_g, ln_b, apply_silu=False).to(x3.dtype)
        return (z.squeeze(1) if squeeze else z), TMT0State(states[:, -1])

    # -- trace forward (the F7 parity contract) ------------------------------
    def trace(self, x) -> TraceResult:
        """Trace-based forward for the trace-vs-BPTT parity contract.

        Same forward math as :meth:`forward` from a zero state, but the state
        path is cut at every step: the backward pass through the returned
        :class:`TraceResult` sees the readout-only state gradient, and the
        decay gradient is carried by ``dt_t = a*dt_{t-1} + a*(1-a)*s_{t-1}``.
        """
        torch = _require_torch()
        x3, squeeze = self._as_btd(x)
        compute = self._compute_dtype(x3)
        W, ln_g, ln_b = (p.to(compute) for p in (self.W, self.ln_g, self.ln_b))
        a = torch.sigmoid(self.decay.to(compute))
        s0 = x3.new_zeros((x3.shape[0], self.d_model), dtype=compute)
        with torch.no_grad():
            scan_states = _linear_scan(x3.to(compute), a.detach(), s0)
        s = s0
        dt = torch.zeros_like(s)
        outs, states, dts = [], [], []
        for t in range(x3.shape[1]):
            xt = x3[:, t]
            prev = s.detach()
            s = prev * a + xt.to(compute)
            dt = a * dt + a * (1.0 - a) * prev
            outs.append(self._readout(s, W, ln_g, ln_b).to(xt.dtype))
            states.append(s)
            dts.append(dt.detach())
        out3 = torch.stack(outs, dim=1)
        return TraceResult(
            out=(out3.squeeze(1) if squeeze else out3),
            new_state=TMT0State(scan_states[:, -1]),
            decaytrace=dts,
            a=a.detach(),
            _out3=out3,
            _x=x3,
            _states=states,
            _block=self,
        )
