"""Delta-rule linear layer, chunkwise-parallel training form.

Reference: unified plan §4.1 - state is a key->value matrix written by a
one-step online gradient (delta rule), consuming the PREVIOUS layer's output,
chunk 64, FP32 state/keys/inversions even under AMP.
Parity contract (§4.4): chunkwise-parallel vs sequential-recurrent outputs and
gradients, rel-err <= 1e-4 against an fp32 reference (fp16 runs are judged at
1e-3, see tools/bench_kernel.py).

Convention (per batch, head): the state is ``S`` of shape ``[K, V]`` with
``K = V = head_dim``. For token ``t`` with L2-normalized key ``k_t``, value
``v_t``, write strength ``beta_t`` and query ``q_t``::

    S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
    o_t = q_t^T S_t

i.e. the output reads the state *after* the token's own write (post-update),
which is causal: ``S_t`` depends only on tokens ``<= t``.

Two forms, one function:
* :meth:`DeltaBlock.chunkwise` - training form. Inside a chunk the recurrence
  is re-expressed in the WY representation: with ``u_t`` defined by
  ``S_t = S_0 + sum_{j<=t} k_j u_j^T``, the chunk solves
  ``(I + tril(diag(beta) K K^T, -1)) U = diag(beta) (V - K S_0)`` (FP32
  triangular solve = the intra-chunk inversion), then
  ``S_C = S_0 + K^T U`` and ``O = Q S_0 + tril(Q K^T) U``.
* :meth:`DeltaBlock.recurrent` - inference form, the token-by-token recurrence.

Kernel dispatch (D1 Arm B)
--------------------------
``kernel="reference"`` (default) is the pure-PyTorch chunkwise form above -
its numerics are unchanged. ``kernel="fla"`` opts into the compiled FLA
Triton chunkwise kernel (``fla.ops.delta_rule.chunk_delta_rule``) with
``scale=1.0`` and the FP32 state carried in and out - the locked D1 Arm B
definition (ADR-0019: "compiled FLA Triton chunkwise, scale=1.0, FP32
state"). FLA's chunk delta rule does not accept float32 activations, so the
activations fed to the kernel follow ``activation_dtype`` (float16/bfloat16
under AMP, float32 otherwise) while the carried state stays FP32 in and out;
:meth:`DeltaBlock.chunkwise_stateless` calls the kernel with no state kwargs,
exactly like the bench arm. The kernel needs CUDA and an importable ``fla``; when either is
missing (or the kernel call raises) the block records the exact reason on
``kernel_fallback_reason`` (see :meth:`DeltaBlock.kernel_report`) and runs the
reference path - a fallback is never silent, and the trainer reports it as
``delta_kernel`` in its metrics. ``allow_fallback=False`` (a strict Arm B run)
turns both of those cases into a RuntimeError carrying the reason instead: a
requested FLA kernel is then never silently replaced by the reference path.

The real FLA-kernel parity check (kernel vs the sequential recurrence, on the
real blocks) runs one-off on the T4 during bake-off setup and is recorded in
RESULTS: ``fla`` cannot execute without CUDA, so the CPU gate only covers the
dispatch, the recorded fallback and the reference path.

All reference block math runs in float32 (state, L2-normalized keys and the
intra-chunk inversion are FP32 by contract, even when the input activations are
half precision); the output is cast back to the input dtype. The only
half-precision path is the FLA kernel's activation dtype (FLA rejects float32
chunk delta kernels); its carried state is still FP32 by contract.

Parameter roles (F3, ADR-0011): q/k/v/o projections are role ``weight``; the
write strength ``beta_proj`` and the output gate ``gate_proj`` are role
``gate`` (weight-decay exempt). :meth:`DeltaBlock.param_roles` returns the full
``role -> [parameters]`` mapping; a parameter whose module has no declared
role is an error, never a silent ``weight`` default.

torch is not a repo dependency: the module imports without it, and the block
constructs only when torch is importable (or ``$TMT_TORCH_SITE`` points at an
offline torch site-packages).
"""

from __future__ import annotations

import inspect
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from tmt3.core.param_roles import ROLES
from tmt3.core.rope import DEFAULT_ROPE_BASE, RoPE, apply_rope


# ---------------------------------------------------------------------------
# optional torch (same convention as train/tracer.py and core/window_attn.py)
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
            "DeltaBlock needs torch; install it or point TMT_TORCH_SITE at the "
            "offline CPU build."
        )
    return torch


def _autocast_active() -> bool:
    """True when an autocast region is active (CUDA or CPU)."""
    t = torch
    if t is None:
        return False
    for args in ((), ("cuda",), ("cpu",)):
        try:
            if t.is_autocast_enabled(*args):
                return True
        except Exception:  # noqa: BLE001 - signature varies across torch
            continue
    return False


def _autocast_off(device):
    """Keep the delta core in FP32 even under an outer AMP autocast region."""
    t = _require_torch()
    autocast = getattr(t, "autocast", None)
    if autocast is None or device is None:
        return nullcontext()
    try:
        return autocast(device_type=device.type, enabled=False)
    except (TypeError, RuntimeError):
        return nullcontext()


#: Lower bound for the key norm before L2 normalization (never divide by 0).
_KEY_EPS = 1e-6

#: Accepted values for :attr:`DeltaBlock.kernel`.
DELTA_KERNELS = ("reference", "fla")

if torch is not None:

    class _ChunkwiseDeltaFn(torch.autograd.Function):
        """Chunk-parallel delta-rule core with a hand-written backward.

        Forward is the exact chunkwise WY form of :meth:`DeltaBlock.recurrent`:
        inside a chunk ``(I + tril(diag(beta) K K^T, -1)) [W|U] = diag(beta)
        [V|K]``, then the inter-chunk state scan ``S' = S + K^T VN`` with
        ``VN = W - U S``, and ``O = Q S + tril(Q K^T) VN``. The FP32 carried
        state is the only sequential part.

        The backward is derived analytically instead of through autograd: the
        reverse state scan accumulates ``dS`` in place (one tensor) and reuses
        the forward's saved ``VN``/prefix states, so the per-iteration
        accumulation nodes autograd would create disappear. The math is the
        exact reverse-mode derivative of the forward - no approximation.
        """

        @staticmethod
        def forward(ctx, q, k, v, beta, s, chunk):
            t = torch
            seq, dh = q.shape[-2], q.shape[-1]
            c = int(chunk)
            n_chunks = (seq + c - 1) // c
            pad = n_chunks * c - seq
            if pad:
                q = t.nn.functional.pad(q, (0, 0, 0, pad))
                k = t.nn.functional.pad(k, (0, 0, 0, pad))
                v = t.nn.functional.pad(v, (0, 0, 0, pad))
                beta = t.nn.functional.pad(beta, (0, pad))
            b, h = q.shape[:2]
            n = b * h
            # [B, H, T, D] -> [NC, N, C, D] in ONE layout copy (view + permute
            # + reshape); chunk slices are then contiguous for every bmm.
            qc = q.view(b, h, n_chunks, c, dh).permute(2, 0, 1, 3, 4).reshape(n_chunks, n, c, dh)
            kc = k.view(b, h, n_chunks, c, dh).permute(2, 0, 1, 3, 4).reshape(n_chunks, n, c, dh)
            vc = v.view(b, h, n_chunks, c, dh).permute(2, 0, 1, 3, 4).reshape(n_chunks, n, c, dh)
            bc = beta.view(b, h, n_chunks, c).permute(2, 0, 1, 3).reshape(n_chunks, n, c)
            nc = n_chunks * n
            q3 = qc.reshape(nc, c, dh)
            k3 = kc.reshape(nc, c, dh)
            v3 = vc.reshape(nc, c, dh)
            b3 = bc.reshape(nc, c)

            eye = t.eye(c, dtype=t.float32, device=q.device)
            kb = k3 * b3[..., None]
            vb = v3 * b3[..., None]
            kk = t.bmm(kb, k3.transpose(-1, -2))
            a = eye + t.tril(kk, diagonal=-1)
            rhs = t.cat((vb, kb), dim=-1)
            # Explicit unit-lower-triangular inverse (C rhs columns beats the
            # 2D-column solve) then one GEMM: the backward becomes GEMM-only.
            ainv = t.linalg.solve_triangular(
                a, eye.expand(nc, c, c), upper=False, unitriangular=True
            )
            sol = t.bmm(ainv, rhs)
            w, u = sol.split((dh, dh), dim=-1)
            w = w.reshape(n_chunks, n, c, dh)
            u = u.reshape(n_chunks, n, c, dh)

            s_in = s.reshape(n, dh, dh)
            st = s_in
            states = []
            v_new_list = []
            for ci in range(n_chunks):
                states.append(st)
                vn = t.baddbmm(w[ci], u[ci], st, beta=1.0, alpha=-1.0)
                st = t.baddbmm(st, kc[ci].transpose(-1, -2), vn)
                v_new_list.append(vn)
            state_prefix = t.stack(states, dim=0)   # [NC, N, K, V]
            v_new = t.stack(v_new_list, dim=0)      # [NC, N, C, V]

            qk = t.bmm(q3, k3.transpose(-1, -2))
            o = t.baddbmm(
                t.bmm(q3, state_prefix.reshape(nc, dh, dh)),
                t.tril(qk),
                v_new.reshape(nc, c, dh),
            )
            o = o.view(n_chunks, n, c, dh).permute(1, 0, 2, 3).reshape(n, n_chunks * c, dh)

            ctx.save_for_backward(q3, k3, v3, b3, ainv, sol, state_prefix, v_new)
            ctx.chunk = c
            ctx.n_chunks = n_chunks
            ctx.bh = (b, h)
            ctx.seq = seq
            ctx.dh = dh
            return o[:, :seq].reshape(b, h, seq, dh), st.reshape(b, h, dh, dh)

        @staticmethod
        def backward(ctx, do, ds_final):
            t = torch
            q3, k3, v3, b3, ainv, sol, state_prefix, v_new = ctx.saved_tensors
            c = ctx.chunk
            n_chunks = ctx.n_chunks
            b, h = ctx.bh
            seq = ctx.seq
            dh = ctx.dh
            n = b * h
            nc = n_chunks * n
            total = n_chunks * c
            if do is None:
                do = t.zeros(b, h, seq, dh, dtype=q3.dtype, device=q3.device)
            if total == seq:  # no padding: skip the zero-fill + copy
                do3 = do.reshape(n, n_chunks, c, dh).permute(1, 0, 2, 3).contiguous()
            else:
                do_p = t.zeros(n, total, dh, dtype=q3.dtype, device=q3.device)
                do_p[:, :seq] = do.reshape(n, seq, dh)
                do3 = do_p.reshape(n, n_chunks, c, dh).permute(1, 0, 2, 3).contiguous()
            do3 = do3.reshape(nc, c, dh)

            sp = state_prefix.reshape(nc, dh, dh)
            vn = v_new.reshape(nc, c, dh)

            # ---- output phase: o = q S + tril(q k^T) vn
            qk = t.bmm(q3, k3.transpose(-1, -2))
            m = t.tril(qk)
            dq3 = t.bmm(do3, sp.transpose(-1, -2))
            dsp = t.bmm(q3.transpose(-1, -2), do3)
            dvn = t.bmm(m.transpose(-1, -2), do3)
            dm = t.bmm(do3, vn.transpose(-1, -2))
            dqk = t.tril(dm)
            dq3 = t.baddbmm(dq3, dqk, k3)
            dk3 = t.bmm(dqk.transpose(-1, -2), q3)

            # ---- reverse state scan
            if ds_final is not None:
                g = ds_final.reshape(n, dh, dh).clone()
            else:
                g = t.zeros(n, dh, dh, dtype=q3.dtype, device=q3.device)
            dw_list = []
            du_list = []
            dk_list = []
            dvn4 = dvn.reshape(n_chunks, n, c, dh)
            k4 = k3.view(n_chunks, n, c, dh)
            sp4 = state_prefix
            vn4 = v_new
            u4 = sol.view(n_chunks, n, c, 2 * dh)[..., dh:]
            dsp4 = dsp.reshape(n_chunks, n, dh, dh)
            for ci in range(n_chunks - 1, -1, -1):
                dvn_c = t.baddbmm(dvn4[ci], k4[ci], g)
                dk_list.append(t.bmm(vn4[ci], g.transpose(-1, -2)))
                g.add_(dsp4[ci])
                dw_list.append(dvn_c)
                du_list.append(t.bmm(dvn_c, sp4[ci].transpose(-1, -2)).neg_())
                g = t.baddbmm(g, u4[ci].transpose(-1, -2), dvn_c, alpha=-1.0)
            dk3.view(n_chunks, n, c, dh).add_(t.stack(dk_list[::-1], dim=0))
            dw = t.stack(dw_list[::-1], dim=0)
            du = t.stack(du_list[::-1], dim=0)

            # ---- WY solve: sol = ainv rhs, ainv = a^-1
            dsol = t.cat((dw, du), dim=-1).reshape(nc, c, 2 * dh)
            drhs = t.bmm(ainv.transpose(-1, -2), dsol)
            da = t.bmm(drhs, sol.transpose(-1, -2)).neg_()
            dkk = t.tril(da, diagonal=-1)
            kb = k3 * b3[..., None]
            dkb = t.bmm(dkk, k3)
            dk3 = t.baddbmm(dk3, dkk.transpose(-1, -2), kb)
            dvb, dkb2 = drhs.split((dh, dh), dim=-1)
            dkb = dkb + dkb2
            dv3 = dvb * b3[..., None]
            dk3 = dk3 + dkb * b3[..., None]
            db3 = (dvb * v3).sum(-1) + (dkb * k3).sum(-1)

            dq = dq3.view(n_chunks, n, c, dh).permute(1, 0, 2, 3).reshape(n, total, dh)
            dk = dk3.view(n_chunks, n, c, dh).permute(1, 0, 2, 3).reshape(n, total, dh)
            dv = dv3.view(n_chunks, n, c, dh).permute(1, 0, 2, 3).reshape(n, total, dh)
            dbeta = db3.view(n_chunks, n, c).permute(1, 0, 2).reshape(n, total)
            return (
                dq[:, :seq].reshape(b, h, seq, dh),
                dk[:, :seq].reshape(b, h, seq, dh),
                dv[:, :seq].reshape(b, h, seq, dh),
                dbeta[:, :seq].reshape(b, h, seq),
                g.reshape(b, h, dh, dh),
                None,
            )


#: Activation dtypes accepted by the FLA kernel path (``activation_dtype``).
#: FLA's chunk delta rule rejects float32, but the block keeps float32 as its
#: default outside AMP so the reference parity contract is unchanged.
FLA_ACTIVATION_DTYPES = ("float16", "bfloat16", "float32")

#: Dtype policy of the FLA kernel path: q/k/v/beta follow ``activation_dtype``;
#: the carried state is float32 in (``initial_state``) and out
#: (``final_state``), independent of the activation dtype (block contract).
FLA_STATE_DTYPE = "float32"


def _load_fla_kernel():
    """``(chunk_delta_rule, None)`` when the FLA Triton kernel can run, else ``(None, reason)``.

    FLA is a Triton/CUDA kernel: it is only resolved when torch reports CUDA
    and ``fla`` imports. Every failure returns the exact reason so the block
    records it - a fallback is never silent.
    """
    t = _require_torch()
    if not t.cuda.is_available():
        return None, "CUDA is not available: the FLA Triton kernel cannot run here"
    try:
        from fla.ops.delta_rule import chunk_delta_rule
    except Exception as exc:  # ImportError, or a broken offline install
        return None, f"fla is not importable: {type(exc).__name__}: {exc}"
    return chunk_delta_rule, None


@dataclass
class DeltaState:
    """Per-(batch, head) key->value matrix, FP32, plus the absolute position.

    ``pos`` is the number of tokens already consumed. When RoPE is enabled it
    is the rotation offset, so a state carried across calls rotates exactly
    like one full-sequence pass. Blocks without RoPE keep it at 0..T and it is
    ignored by the recurrence.
    """

    s: Any = None  # [B, H, K, V] float32
    pos: int = 0


class DeltaBlock:
    """Gated delta-rule layer (chunkwise training form + recurrent inference).

    ``use_rope`` (default off) rotates q/k with the shared RoPE convention
    (:mod:`tmt3.core.rope`) before the delta recurrence - the same frozen
    table every other block uses. Off by default: the delta state is already
    order-sensitive and the plan puts RoPE in the attention reference, so the
    original block behaviour is preserved unless an assembled stack asks for
    positional rotation explicitly.

    ``kernel`` selects the chunkwise training kernel: ``"reference"`` (the
    pure-PyTorch form, default) or ``"fla"`` (the compiled FLA Triton kernel,
    ``scale=1.0``, FP32 state). With ``"fla"`` the resolution happens at
    construction: :attr:`kernel_used` is ``"fla"`` only if CUDA is available
    and ``fla`` imports, otherwise it is ``"reference"`` and
    :attr:`kernel_fallback_reason` says why. A failing kernel call at run time
    flips the block back the same way - always with the reason recorded.
    ``allow_fallback`` (default True) preserves that recorded-fallback
    behaviour; with False the two cases raise a RuntimeError carrying the
    reason instead, so a strict run can never silently use the reference path.
    """

    #: RoPE base frequency when positional rotation is enabled.
    rope_base = DEFAULT_ROPE_BASE

    #: Run the four delta projections through autocast FP16 GEMMs on T4-class
    #: hardware. The delta core and its carried state stay FP32; only the
    #: projection outputs are rounded to the autocast dtype. Off outside AMP
    #: (and on sm_61 the gating keeps the locked FP32 FusedLinearNN path).
    fp16_proj = os.environ.get("TMT_DELTA_FP16_PROJ", "1") != "0"

    #: Which delta projections may use the FP16-AMP T4 path: ``all``, ``vo``,
    #: ``o`` or ``qk``. Exists to price the accuracy/speed trade-off.
    fp16_proj_scope = os.environ.get("TMT_DELTA_FP16_PROJ_SCOPE", "all")

    def __init__(
        self,
        d_model: int = 640,
        n_heads: int = 8,
        chunk: int = 64,
        use_rope: bool = False,
        kernel: str = "reference",
        allow_fallback: bool = True,
    ) -> None:
        t = _require_torch()
        if n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {n_heads}")
        if d_model < 1 or d_model % n_heads:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if chunk < 1:
            raise ValueError(f"chunk must be >= 1, got {chunk}")
        if kernel not in DELTA_KERNELS:
            raise ValueError(f"kernel must be one of {DELTA_KERNELS}, got {kernel!r}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.chunk = int(chunk)
        self.use_rope = bool(use_rope)
        #: Requested chunkwise kernel (``"reference"`` or ``"fla"``).
        self.kernel = kernel
        #: Kernel actually used: ``"reference"`` until a requested FLA kernel resolves.
        self.kernel_used: str | None = "reference"
        #: Why a requested kernel fell back to the reference path (None = no fallback).
        self.kernel_fallback_reason: str | None = None
        #: Whether an unresolvable/failing FLA kernel may fall back to the
        #: reference path (False = raise with the reason instead).
        self.allow_fallback = bool(allow_fallback)
        self._fla_op = None
        if kernel == "fla":
            self._fla_op, reason = _load_fla_kernel()
            if self._fla_op is None:
                if not self.allow_fallback:
                    raise RuntimeError(
                        "FLA kernel requested with allow_fallback=False but it "
                        f"cannot run: {reason}"
                    )
                self.kernel_fallback_reason = reason
            else:
                self.kernel_used = "fla"
        if self.use_rope and self.head_dim % 2:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        #: The shared RoPE convention, or None when positional rotation is off.
        self.rope = RoPE(self.head_dim, self.rope_base) if self.use_rope else None

        self.q_proj = t.nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = t.nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = t.nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = t.nn.Linear(self.d_model, self.d_model, bias=False)
        self.beta_proj = t.nn.Linear(self.d_model, self.n_heads)  # write strength
        self.gate_proj = t.nn.Linear(self.d_model, self.n_heads)  # output gate

        for lin in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            t.nn.init.xavier_uniform_(lin.weight)
        t.nn.init.xavier_uniform_(self.beta_proj.weight)
        t.nn.init.zeros_(self.beta_proj.bias)
        t.nn.init.xavier_uniform_(self.gate_proj.weight)
        t.nn.init.zeros_(self.gate_proj.bias)

    # -- state -------------------------------------------------------------
    def init_state(self, batch: int, device: Any = None, dtype: Any = None) -> DeltaState:
        """Zero state ``[batch, H, K, V]``.

        ``dtype`` is accepted for interface compatibility but the state is
        always float32: the FP32-state contract holds under AMP (plan §5).
        """
        t = _require_torch()
        if batch < 0:
            raise ValueError(f"batch must be >= 0, got {batch}")
        return DeltaState(
            s=t.zeros(
                batch,
                self.n_heads,
                self.head_dim,
                self.head_dim,
                device=device,
                dtype=t.float32,
            )
        )

    def _state_tensor(self, state, batch: int, device) -> Any:
        """Coerce ``state`` (DeltaState, raw tensor or None) to FP32 ``[B,H,K,V]``."""
        t = _require_torch()
        if state is None:
            return t.zeros(
                batch, self.n_heads, self.head_dim, self.head_dim,
                device=device, dtype=t.float32,
            )
        if isinstance(state, DeltaState):
            s = state.s
            if s is None:
                return t.zeros(
                    batch, self.n_heads, self.head_dim, self.head_dim,
                    device=device, dtype=t.float32,
                )
        elif isinstance(state, t.Tensor):
            s = state
        else:
            raise TypeError(f"state must be a DeltaState or None, got {type(state)!r}")
        expected = (batch, self.n_heads, self.head_dim, self.head_dim)
        if tuple(s.shape) != expected:
            raise ValueError(f"state shape mismatch: expected {expected}, got {tuple(s.shape)}")
        return s.float().to(device)

    # -- internals ---------------------------------------------------------
    def _use_fp16_proj(self, lin):
        """Whether ``lin`` is in the configured FP16-AMP projection scope."""
        if not self.fp16_proj:
            return False
        scope = self.fp16_proj_scope
        if scope == "vo":
            return lin is self.v_proj or lin is self.o_proj
        if scope == "o":
            return lin is self.o_proj
        if scope == "qk":
            return lin is self.q_proj or lin is self.k_proj
        return True

    def _linear(self, x, lin):
        """Bias-free projection through the shared NN-GEMM fast path on CUDA."""
        t = torch
        if (
            self._use_fp16_proj(lin)
            and x.is_cuda
            and x.dtype == t.float32
            and lin.weight.is_cuda
            and lin.bias is None
            and _autocast_active()
        ):
            try:
                if tuple(t.cuda.get_device_capability(x.device)) >= (7, 5):
                    # FP16-AMP T4 path: the core and state remain FP32; the
                    # projection output is rounded to the autocast dtype.
                    return lin(x)
            except Exception:  # noqa: BLE001 - fall back to the FP32 path
                pass
        if (
            t is not None
            and not getattr(lin, "_forward_hooks", None)
            and x.is_cuda
            and x.dtype == t.float32
            and lin.weight.is_cuda
            and lin.weight.dtype == t.float32
            and lin.bias is None
        ):
            try:
                from tmt3.core import _triton_tmt0

                if (
                    t.is_grad_enabled()
                    and (x.requires_grad or lin.weight.requires_grad)
                    and _triton_tmt0.triton_available()
                ):
                    # The delta core is FP32 by contract. Under an outer AMP
                    # autocast region the raw torch.mm inside FusedLinearNN
                    # would autocast its output to FP16 while the saved FP32
                    # weight makes the backward fail on a Half x float matmul;
                    # keep this GEMM and its backward in FP32. No-op when AMP
                    # is inactive (the locked sm_61 FP32 path).
                    with _autocast_off(x.device):
                        return _triton_tmt0.FusedLinearNN.apply(x, lin.weight)
            except Exception:  # noqa: BLE001 - fall back to PyTorch Linear
                pass
        return lin(x)

    def _project(self, x):
        """Project ``x`` [B, T, d_model] to the per-head delta-rule inputs.

        Returns ``(q, k, v, beta, gate)``: ``q``/``k``/``v`` are FP32
        ``[B, H, T, head_dim]`` (keys L2-normalized), ``beta`` FP32 ``[B, H, T]``
        and ``gate`` FP32 ``[B, T, H]``.
        """
        t = _require_torch()
        if x.dim() != 3:
            raise ValueError(f"x must be [B, T, d_model], got shape {tuple(x.shape)}")
        b, seq, d = x.shape
        if d != self.d_model:
            raise ValueError(f"expected d_model={self.d_model}, got {d}")
        if seq < 1:
            raise ValueError("x must contain at least one token")
        h, dh = self.n_heads, self.head_dim

        xf = x.float()
        q = self._linear(xf, self.q_proj).view(b, seq, h, dh).transpose(1, 2)
        k = self._linear(xf, self.k_proj).view(b, seq, h, dh).transpose(1, 2)
        v = self._linear(xf, self.v_proj).view(b, seq, h, dh).transpose(1, 2)
        beta = t.sigmoid(self.beta_proj(xf).float()).transpose(1, 2)  # [B, H, T]
        gate = t.sigmoid(self.gate_proj(xf).float())  # [B, T, H]

        q, k, v = q.float(), k.float(), v.float()
        # L2-normalized keys, always FP32 (plan §5).
        k = k / k.norm(dim=-1, keepdim=True).clamp_min(_KEY_EPS)
        return q, k, v, beta.float(), gate

    # -- shared RoPE (opt-in) ------------------------------------------------
    def _rope_tables(self, n_pos: int, device: Any = None):
        """``(cos, sin)`` ``[n_pos, head_dim // 2]`` float32, shared convention."""
        if self.rope is None:
            raise RuntimeError(
                "RoPE is disabled on this DeltaBlock (construct with use_rope=True)"
            )
        return self.rope.tables(n_pos, device=device)

    def _rotate_qk(self, q, k, start: int):
        """Apply the shared RoPE to q/k at absolute positions ``start..start+T``."""
        if self.rope is None:
            return q, k
        cos, sin = self._rope_tables(start + q.shape[-2], device=q.device)
        return (
            apply_rope(q, cos[start:], sin[start:]),
            apply_rope(k, cos[start:], sin[start:]),
        )

    def _finish(self, out_bhtd, gate, x_dtype):
        """Gated output projection: [B, H, T, D] FP32 -> [B, T, d_model]."""
        b, h, seq, dh = out_bhtd.shape
        out = out_bhtd.transpose(1, 2) * gate[..., None]  # [B, T, H, D]
        out = self._linear(out.reshape(b, seq, h * dh), self.o_proj)
        return out.to(x_dtype)

    # -- public interface --------------------------------------------------
    def kernel_report(self) -> dict:
        """Requested vs used chunkwise kernel (+ why it fell back, None if not)."""
        return {
            "requested": self.kernel,
            "used": self.kernel_used,
            "reason": self.kernel_fallback_reason,
        }

    def chunkwise(self, x, state: DeltaState | None = None, activation_dtype=None):
        """Training form (chunkwise-parallel). Returns (out, new_state).

        ``x`` is ``[B, T, d_model]``; the sequence is processed in chunks of
        ``self.chunk`` (the tail chunk is zero-padded and sliced back off).
        ``state.pos`` (RoPE only) is the absolute offset of ``x[0]``.

        ``activation_dtype`` is the dtype fed to the FLA kernel (FLA rejects
        float32 chunk delta kernels). ``None`` follows the outer autocast dtype
        when AMP is active, keeps a half-precision input's dtype (never upcasts
        it to float32), and is float32 otherwise; an explicit torch dtype always
        wins. It only affects the FLA path - the reference kernel and the
        carried state are always FP32 (see :data:`FLA_STATE_DTYPE`).

        Dispatches on :attr:`kernel`: the pure-PyTorch reference (default) or
        the FLA Triton kernel. A requested kernel that cannot run falls back
        to the reference with :attr:`kernel_fallback_reason` recorded - unless
        ``allow_fallback=False``, which raises with the reason instead.
        """
        start = int(state.pos) if isinstance(state, DeltaState) else 0
        q, k, v, beta, gate = self._project(x)
        q, k = self._rotate_qk(q, k, start)
        b, _, seq, _ = q.shape
        s = self._state_tensor(state, b, q.device)
        # q is FP32 by contract (_project), so the input dtype comes from x:
        # a half input must reach FLA as FP16, never upcast to FP32.
        dtype = self._resolve_activation_dtype(
            activation_dtype, q.device, input_dtype=x.dtype
        )

        out, s = self._dispatch_chunkwise(
            q, k, v, beta, s, stateless=False, activation_dtype=dtype
        )
        return self._finish(out, gate, x.dtype), DeltaState(s=s, pos=start + seq)

    def chunkwise_stateless(self, x, activation_dtype=None):
        """Chunkwise form with no carried state. Returns just the output.

        The FLA kernel is called exactly like ``tools/bench_kernel.py``:
        ``chunk_delta_rule(q, k, v, beta, scale=1.0)`` plus ``head_first=False``
        when the op exposes the layout flag - no ``initial_state``, no
        ``output_final_state`` and no ``use_initial_state``. The reference path
        starts from the zero state and discards its final state.

        ``activation_dtype`` has the same meaning as in :meth:`chunkwise`.
        """
        q, k, v, beta, gate = self._project(x)
        q, k = self._rotate_qk(q, k, 0)
        # Same as chunkwise: q is FP32 by contract, the input dtype is x's.
        dtype = self._resolve_activation_dtype(
            activation_dtype, q.device, input_dtype=x.dtype
        )

        out, _ = self._dispatch_chunkwise(
            q, k, v, beta, None, stateless=True, activation_dtype=dtype
        )
        return self._finish(out, gate, x.dtype)

    def _dispatch_chunkwise(self, q, k, v, beta, s, *, stateless, activation_dtype):
        """Kernel dispatch with the recorded/strict fallback contract.

        ``s`` is the carried FP32 state (stateful) or None (stateless, where the
        FLA call omits every state kwarg and the reference starts from zeros).
        """
        with _autocast_off(q.device):
            if self.kernel_used == "fla":
                try:
                    return self._chunkwise_fla(
                        q, k, v, beta, s,
                        stateless=stateless, activation_dtype=activation_dtype,
                    )
                except Exception as exc:  # recorded, never swallowed
                    if not self.allow_fallback:
                        raise RuntimeError(
                            "FLA kernel call failed with allow_fallback=False: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    self.kernel_used = "reference"
                    self.kernel_fallback_reason = (
                        f"FLA kernel call failed: {type(exc).__name__}: {exc}"
                    )
            if s is None:
                s = self._state_tensor(None, q.shape[0], q.device)
            return self._chunkwise_reference(q, k, v, beta, s)

    def _resolve_activation_dtype(self, activation_dtype, device=None, input_dtype=None):
        """Dtype fed to the FLA kernel: explicit request > autocast > input > FP32.

        An explicit torch dtype always wins. ``None`` means "follow the actual
        dtype": inside ``torch.autocast`` that is the autocast dtype (float16
        or bfloat16, the AMP training path); otherwise half-precision input
        tensors keep their dtype (never upcast to FP32 for the kernel) and
        everything else is float32 - the block's original default. Only
        float16/bfloat16/float32 are accepted.
        """
        t = _require_torch()
        if activation_dtype is not None:
            if not isinstance(activation_dtype, t.dtype):
                raise TypeError(
                    "activation_dtype must be a torch.dtype or None, got "
                    f"{type(activation_dtype).__name__}"
                )
            if activation_dtype not in (t.float16, t.bfloat16, t.float32):
                raise ValueError(
                    f"activation_dtype must be one of {FLA_ACTIVATION_DTYPES}, "
                    f"got {activation_dtype}"
                )
            return activation_dtype
        device_type = getattr(device, "type", None) or (
            "cuda" if t.cuda.is_available() else "cpu"
        )
        try:
            enabled = t.is_autocast_enabled(device_type)
        except TypeError:  # torch without the device_type argument
            enabled = (
                t.is_autocast_enabled()
                if device_type == "cuda"
                else getattr(t, "is_autocast_cpu_enabled", lambda: False)()
            )
        if not enabled:
            # Never upcast already-half inputs: FLA rejects float32 activations.
            return input_dtype if input_dtype in (t.float16, t.bfloat16) else t.float32
        getter = getattr(t, "get_autocast_dtype", None)
        dtype = None
        if getter is not None:
            try:
                dtype = getter(device_type)
            except TypeError:
                dtype = None
        if dtype is None:
            dtype = (
                getattr(t, "get_autocast_gpu_dtype", lambda: None)()
                if device_type == "cuda"
                else getattr(t, "get_autocast_cpu_dtype", lambda: None)()
            )
        if dtype in (t.float16, t.bfloat16):
            return dtype
        # Never upcast already-half inputs: FLA rejects float32 activations.
        return input_dtype if input_dtype in (t.float16, t.bfloat16) else t.float32

    def _chunkwise_reference(self, q, k, v, beta, s):
        """The pure-PyTorch chunkwise form (the original block math, unchanged).

        Dispatches to :class:`_ChunkwiseDeltaFn`: the chunk-level steps are
        batched over every chunk at once and only the inter-chunk state scan is
        sequential (it is a true recurrence). The math is exactly the per-chunk
        loop it replaces: the same WY solve, the same post-update read and the
        same FP32 carried state.
        """
        return _ChunkwiseDeltaFn.apply(q, k, v, beta, s, self.chunk)

    def _chunkwise_fla(
        self, q, k, v, beta, s, *, stateless=False, activation_dtype=None
    ):
        """Run the FLA Triton chunkwise kernel on the projected inputs.

        FLA takes ``[B, T, H, D]`` activations (``[B, T, H]`` beta) and a
        ``[B, H, K, V]`` state. The block's math is unscaled
        (``o_t = q_t^T S_t``), so the attention scale is pinned to 1.0 - FLA's
        default 1/sqrt(D) is a different convention (measured on T4: rel-err
        0.888 vs 5.6e-4 with scale=1.0).

        Dtypes: q/k/v/beta are cast to the resolved ``activation_dtype``
        (explicit request, autocast dtype, half input dtype, else float32)
        immediately before the call and are never cast back to FP32 for the
        kernel - FLA's chunk delta rule rejects float32 activations. The
        carried state is the exception: it stays FP32 in (``initial_state``)
        and out (``final_state``), per the block contract.

        ``stateless=True`` omits ``initial_state``/``output_final_state``/
        ``use_initial_state`` entirely: ``chunk_delta_rule(q, k, v, beta,
        scale=1.0)`` (+ ``head_first=False`` when the op exposes it), matching
        the bench arm. ``s`` is then ignored and the returned final state is
        None.
        """
        op = self._fla_op
        if op is None:
            raise RuntimeError("no FLA kernel resolved")
        t = _require_torch()
        dtype = self._resolve_activation_dtype(
            activation_dtype, q.device, input_dtype=q.dtype
        )
        qf = q.transpose(1, 2).to(dtype).contiguous()
        kf = k.transpose(1, 2).to(dtype).contiguous()
        vf = v.transpose(1, 2).to(dtype).contiguous()
        bf = beta.transpose(1, 2).to(dtype).contiguous()

        kwargs = {"scale": 1.0}
        if not stateless:
            if s is None:
                raise RuntimeError("stateful FLA call without a carried state")
            # The state is FP32 by contract even when the activations are half.
            kwargs["initial_state"] = s.float()
            kwargs["output_final_state"] = True
        try:
            params = inspect.signature(op).parameters
        except (TypeError, ValueError):  # opaque callable: keep the documented kwargs
            params = {}
        if "head_first" in params:  # pin the [B, T, H, D] layout explicitly
            kwargs["head_first"] = False
        if not stateless and "use_initial_state" in params:
            # never let the carried state be ignored
            kwargs["use_initial_state"] = True

        result = op(qf, kf, vf, bf, **kwargs)
        out, final_state = result if isinstance(result, tuple) else (result, None)
        out = out.transpose(1, 2).float()
        if tuple(out.shape) != tuple(q.shape):
            raise RuntimeError(
                f"FLA output shape {tuple(out.shape)} != expected {tuple(q.shape)}"
            )
        if stateless:
            return out, None
        if final_state is None:
            raise RuntimeError("FLA returned no final state (output_final_state=True)")
        final_state = final_state.float()
        expected = (q.shape[0], self.n_heads, self.head_dim, self.head_dim)
        if tuple(final_state.shape) != expected:
            raise RuntimeError(
                f"FLA state shape {tuple(final_state.shape)} != expected {expected}"
            )
        return out, final_state

    def recurrent(self, x, state: DeltaState | None = None):
        """Inference form (sequential recurrence). Returns (out, new_state)."""
        t = _require_torch()
        start = int(state.pos) if isinstance(state, DeltaState) else 0
        q, k, v, beta, gate = self._project(x)
        q, k = self._rotate_qk(q, k, start)
        b, _, seq, _ = q.shape
        s = self._state_tensor(state, b, q.device)

        with _autocast_off(q.device):
            outs = []
            for i in range(seq):
                qi, ki, vi, bi = q[:, :, i], k[:, :, i], v[:, :, i], beta[:, :, i]
                err = vi - t.einsum("bhk,bhkv->bhv", ki, s)
                s = s + bi[..., None, None] * ki[..., :, None] * err[..., None, :]
                outs.append(t.einsum("bhk,bhkv->bhv", qi, s))
            out = t.stack(outs, dim=2)

        return self._finish(out, gate, x.dtype), DeltaState(s=s, pos=start + seq)

    def parameters(self):
        """Trainable tensors, in a stable order: q, k, v, o, beta, gate."""
        out = []
        for lin in (
            self.q_proj, self.k_proj, self.v_proj, self.o_proj,
            self.beta_proj, self.gate_proj,
        ):
            out.extend(lin.parameters())
        return out

    def named_parameters(self) -> dict[str, Any]:
        """``name -> tensor`` view for the optimizer parameter-role API."""
        return {
            f"{mod}.{name}": p
            for mod in ("q_proj", "k_proj", "v_proj", "o_proj", "beta_proj", "gate_proj")
            for name, p in getattr(self, mod).named_parameters()
        }

    # -- parameter-role taxonomy (F3, ADR-0011) ----------------------------
    #: module attribute -> role. Every trainable module must appear here: the
    #: delta state itself is activation, not a parameter, so no role is
    #: ``memory``; beta (write strength) and the output gate are wd-exempt.
    PARAM_ROLE_TAGS = {
        "q_proj": "weight",
        "k_proj": "weight",
        "v_proj": "weight",
        "o_proj": "weight",
        "beta_proj": "gate",
        "gate_proj": "gate",
    }

    def param_roles(self) -> dict[str, list]:
        """role -> [parameters] covering EVERY parameter (ADR-0011).

        Roles come from :attr:`PARAM_ROLE_TAGS`. A parameter whose owning
        module is not declared there raises the named untagged-parameter
        error - there is no ``weight`` default. Every role of
        :data:`tmt3.core.param_roles.ROLES` is a key (empty list when unused).
        """
        roles = {role: [] for role in ROLES}
        for name, param in self.named_parameters().items():
            owner = name.split(".", 1)[0]
            role = self.PARAM_ROLE_TAGS.get(owner)
            if role not in roles:
                raise ValueError(
                    f"untagged parameter {name!r} of {type(self).__name__}: "
                    f"module {owner!r} has no role in PARAM_ROLE_TAGS; "
                    f"expected one of {ROLES}"
                )
            roles[role].append(param)
        return roles
