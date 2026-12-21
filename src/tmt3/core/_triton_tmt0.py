"""Optional Triton kernels for TMT0 (CUDA, FP32 compute).

The TMT0 recurrence ``s_t = a * s_{t-1} + x_t`` is elementwise across the
model dimension. A per-(batch, dim) thread loop over time reads/writes each
state element exactly once, replacing the O(log T) doubling scan's repeated
passes (and the old O(T) Python loop). The backward kernel does the exact
reverse recurrence in one pass and accumulates the decay gradient.

Everything here is optional: if Triton/CUDA/FP32 is unavailable the caller
falls back to the pure-PyTorch scan in :mod:`tmt3.core.tmt0_block`.
"""

from __future__ import annotations

from contextlib import nullcontext

try:  # pragma: no cover - exercised only where triton is installed
    import torch
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001  # pragma: no cover
    torch = None
    triton = None
    tl = None
    _HAVE_TRITON = False


def _autocast_off(device):
    """Disable autocast for the enclosed ops (no-op outside an AMP region).

    torch.compile with ``backward_pass_autocast='same_as_forward'`` replays the
    forward's autocast state in the traced backward: a FP32 GEMM saved by the
    forward would silently run as FP16 in the backward while eager runs it in
    FP32. Wrapping the backward GEMMs keeps the FP32 contract identical in
    both modes; outside an autocast region this is a no-op cost.
    """
    t = torch
    if t is None or device is None:
        return nullcontext()
    try:
        return t.autocast(device_type=device.type, enabled=False)
    except (TypeError, RuntimeError):
        return nullcontext()


if _HAVE_TRITON:

    @triton.jit
    def _scan_fwd_kernel(
        x_ptr, a_ptr, s0_ptr, y_ptr,
        D, T,
        BLOCK: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        b = tl.program_id(1)
        offs = pid_d * BLOCK + tl.arange(0, BLOCK)
        mask = offs < D
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(s0_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        base = b * T * D
        for t in range(T):
            idx = base + t * D + offs
            x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            s = s * a + x
            tl.store(y_ptr + idx, s, mask=mask)

    @triton.jit
    def _scan_bwd_kernel(
        gy_ptr, y_ptr, a_ptr, s0_ptr,
        dx_ptr, da_part_ptr, ds0_ptr,
        D, T,
        BLOCK: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        b = tl.program_id(1)
        offs = pid_d * BLOCK + tl.arange(0, BLOCK)
        mask = offs < D
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        da = tl.zeros([BLOCK], dtype=tl.float32)
        q = tl.zeros([BLOCK], dtype=tl.float32)
        base = b * T * D
        for rev in range(T - 1):
            t = T - 1 - rev
            idx = base + t * D + offs
            g = tl.load(gy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            q = g + a * q
            tl.store(dx_ptr + idx, q, mask=mask)
            prev = tl.load(y_ptr + idx - D, mask=mask, other=0.0).to(tl.float32)
            da += q * prev
        # t = 0: the previous state is the initial state s0
        idx0 = base + offs
        g0 = tl.load(gy_ptr + idx0, mask=mask, other=0.0).to(tl.float32)
        q = g0 + a * q
        tl.store(dx_ptr + idx0, q, mask=mask)
        s0 = tl.load(s0_ptr + b * D + offs, mask=mask, other=0.0).to(tl.float32)
        da += q * s0
        tl.store(da_part_ptr + b * D + offs, da, mask=mask)
        tl.store(ds0_ptr + b * D + offs, a * q, mask=mask)

    def scan_forward(x, a, s0):
        """Triton recurrence forward. ``x`` [B,T,D], ``a`` [D], ``s0`` [B,D].

        ``x`` may be FP16 (the AMP residual stream): the kernel converts each
        element to FP32 in registers, so the recurrence still runs in FP32. The
        returned states are FP32 either way - the readout consumes FP32 states.
        """
        import torch

        B, T, D = x.shape
        out_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        y = torch.empty(x.shape, device=x.device, dtype=out_dtype)
        block = 128
        grid = (triton.cdiv(D, block), B)
        _scan_fwd_kernel[grid](x, a, s0, y, D, T, BLOCK=block, num_warps=2)
        return y

    def scan_backward(grad_y, y, a, s0, dx_dtype=None):
        """Triton recurrence backward: returns ``(dx, da, ds0)``.

        ``dx_dtype`` lets the caller write ``dx`` directly in the dtype of the
        original block input (FP16 under AMP): the downstream cast would round
        it to that dtype anyway, so this is bit-identical and one kernel less.
        """
        import torch

        B, T, D = grad_y.shape
        dx = torch.empty(
            grad_y.shape, device=grad_y.device, dtype=dx_dtype or grad_y.dtype
        )
        da_part = torch.empty((B, D), device=grad_y.device, dtype=torch.float32)
        ds0 = torch.empty_like(s0)
        block = 128
        grid = (triton.cdiv(D, block), B)
        _scan_bwd_kernel[grid](
            grad_y.contiguous(), y, a, s0,
            dx, da_part, ds0,
            D, T,
            BLOCK=block, num_warps=2,
        )
        da = da_part.sum(dim=0)
        return dx, da, ds0

    # ------------------------------------------------------------------
    # Fused RMSNorm (FP32, CUDA)
    # ------------------------------------------------------------------
    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr, w_ptr, y_ptr, inv_ptr,
        rows, D, eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / D
        inv = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * D + offs, x * inv * w, mask=mask)
        tl.store(inv_ptr + row, inv)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        g_ptr, x_ptr, w_ptr, inv_ptr,
        dx_ptr, part_ptr,
        rows, D,
        ROWS_PER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros([BLOCK], dtype=tl.float32)
        row_start = pid_r * ROWS_PER
        for i in range(ROWS_PER):
            row = row_start + i
            if row < rows:
                idx = row * D + offs
                g = tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                inv = tl.load(inv_ptr + row).to(tl.float32)
                dot = tl.sum(g * w * x, axis=0)
                dx = inv * g * w - (inv * inv * inv / D) * x * dot
                tl.store(dx_ptr + idx, dx, mask=mask)
                dw += g * x * inv
        tl.store(part_ptr + pid_r * D + offs, dw, mask=mask)

    # ------------------------------------------------------------------
    # Fused residual-add + RMSNorm (FP32, CUDA)
    # ------------------------------------------------------------------
    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        r_ptr, d_ptr, w_ptr, xnew_ptr, y_ptr, inv_ptr,
        rows, D, eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        idx = row * D + offs
        r = tl.load(r_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(d_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        x = r + d
        tl.store(xnew_ptr + idx, x, mask=mask)
        var = tl.sum(x * x, axis=0) / D
        inv = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + idx, x * inv * w, mask=mask)
        tl.store(inv_ptr + row, inv)

    @triton.jit
    def _add_rmsnorm_bwd_kernel(
        gx_ptr, gy_ptr, xnew_ptr, w_ptr, inv_ptr,
        dx_ptr, part_ptr,
        rows, D,
        ROWS_PER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros([BLOCK], dtype=tl.float32)
        row_start = pid_r * ROWS_PER
        for i in range(ROWS_PER):
            row = row_start + i
            if row < rows:
                idx = row * D + offs
                gx = tl.load(gx_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                gy = tl.load(gy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(xnew_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                inv = tl.load(inv_ptr + row).to(tl.float32)
                dot = tl.sum(gy * w * x, axis=0)
                dxn = inv * gy * w - (inv * inv * inv / D) * x * dot
                tl.store(dx_ptr + idx, gx + dxn, mask=mask)
                dw += gy * x * inv
        tl.store(part_ptr + pid_r * D + offs, dw, mask=mask)

    @triton.jit
    def _layernorm_fwd_kernel(
        x_ptr, w_ptr, b_ptr, y_ptr, mean_ptr, inv_ptr,
        rows, D, eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        idx = row * D + offs
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        inv = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + idx, xc * inv * w + b, mask=mask)
        tl.store(mean_ptr + row, mean)
        tl.store(inv_ptr + row, inv)

    @triton.jit
    def _layernorm_bwd_kernel(
        gy_ptr, x_ptr, w_ptr, mean_ptr, inv_ptr,
        dx_ptr, partw_ptr, partb_ptr,
        rows, D,
        ROWS_PER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros([BLOCK], dtype=tl.float32)
        db = tl.zeros([BLOCK], dtype=tl.float32)
        row_start = pid_r * ROWS_PER
        for i in range(ROWS_PER):
            row = row_start + i
            if row < rows:
                idx = row * D + offs
                gy = tl.load(gy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                mean = tl.load(mean_ptr + row).to(tl.float32)
                inv = tl.load(inv_ptr + row).to(tl.float32)
                h = (x - mean) * inv
                gyw = gy * w
                mean_gyw = tl.sum(gyw, axis=0) / D
                mean_gyw_h = tl.sum(gyw * h, axis=0) / D
                dx = inv * (gyw - mean_gyw - h * mean_gyw_h)
                tl.store(dx_ptr + idx, dx, mask=mask)
                dw += gy * h
                db += gy
        tl.store(partw_ptr + pid_r * D + offs, dw, mask=mask)
        tl.store(partb_ptr + pid_r * D + offs, db, mask=mask)

    def layernorm_forward(x, weight, bias, eps):
        import torch

        D = x.shape[-1]
        xf = x.contiguous().reshape(-1, D)
        rows = xf.shape[0]
        y = torch.empty_like(xf)
        mean = torch.empty((rows,), device=x.device, dtype=torch.float32)
        inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
        block = _next_pow2(D)
        _layernorm_fwd_kernel[(rows,)](
            xf, weight, bias, y, mean, inv, rows, D, float(eps),
            BLOCK=block, num_warps=4 if block <= 512 else 8,
        )
        return y.reshape_as(x), mean, inv

    def layernorm_backward(gy, x, weight, mean, inv):
        import torch

        D = x.shape[-1]
        xf = x.contiguous().reshape(-1, D)
        gyf = gy.contiguous().reshape(-1, D)
        rows = xf.shape[0]
        dx = torch.empty_like(xf)
        block = _next_pow2(D)
        rows_per = 16
        n_tiles = triton.cdiv(rows, rows_per)
        partw = torch.empty((n_tiles, D), device=x.device, dtype=torch.float32)
        partb = torch.empty((n_tiles, D), device=x.device, dtype=torch.float32)
        _layernorm_bwd_kernel[(n_tiles,)](
            gyf, xf, weight, mean, inv, dx, partw, partb, rows, D,
            ROWS_PER=rows_per, BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        return dx.reshape_as(x), partw.sum(dim=0), partb.sum(dim=0)

    class FusedLayerNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, bias, eps):
            y, mean, inv = layernorm_forward(x, weight, bias, float(eps))
            ctx.save_for_backward(x, weight, mean, inv)
            return y

        @staticmethod
        def backward(ctx, grad_y):
            x, weight, mean, inv = ctx.saved_tensors
            dx, dw, db = layernorm_backward(grad_y, x, weight, mean, inv)
            return dx, dw, db, None

    @triton.jit
    def _add_silu_rmsnorm_fwd_kernel(
        r_ptr, z_ptr, w_ptr, xnew_ptr, y_ptr, inv_ptr,
        rows, D, eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        idx = row * D + offs
        r = tl.load(r_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-z))
        x = r + z * s
        tl.store(xnew_ptr + idx, x, mask=mask)
        var = tl.sum(x * x, axis=0) / D
        inv = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + idx, x * inv * w, mask=mask)
        tl.store(inv_ptr + row, inv)

    @triton.jit
    def _add_silu_rmsnorm_bwd_kernel(
        gx_ptr, gy_ptr, xnew_ptr, z_ptr, w_ptr, inv_ptr,
        dx_ptr, dz_ptr, part_ptr,
        rows, D,
        ROWS_PER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros([BLOCK], dtype=tl.float32)
        row_start = pid_r * ROWS_PER
        for i in range(ROWS_PER):
            row = row_start + i
            if row < rows:
                idx = row * D + offs
                gx = tl.load(gx_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                gy = tl.load(gy_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(xnew_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                inv = tl.load(inv_ptr + row).to(tl.float32)
                gyw = gy * w
                dot = tl.sum(gyw * x, axis=0)
                dx = gx + inv * gyw - (inv * inv * inv / D) * x * dot
                s = 1.0 / (1.0 + tl.exp(-z))
                dsilu = s * (1.0 + z * (1.0 - s))
                tl.store(dx_ptr + idx, dx, mask=mask)
                tl.store(dz_ptr + idx, dx * dsilu, mask=mask)
                dw += gy * x * inv
        tl.store(part_ptr + pid_r * D + offs, dw, mask=mask)

    def add_silu_rmsnorm_forward(residual, z, w, eps):
        import torch

        D = residual.shape[-1]
        r = residual.contiguous().reshape(-1, D)
        zf = z.contiguous().reshape(-1, D)
        rows = r.shape[0]
        xnew = torch.empty_like(r)
        y = torch.empty_like(r)
        inv = torch.empty((rows,), device=residual.device, dtype=torch.float32)
        block = _next_pow2(D)
        _add_silu_rmsnorm_fwd_kernel[(rows,)](
            r, zf, w, xnew, y, inv, rows, D, float(eps),
            BLOCK=block, num_warps=4 if block <= 512 else 8,
        )
        return xnew.reshape_as(residual), y.reshape_as(residual), inv

    def add_silu_rmsnorm_backward(gx, gy, xnew, z, w, inv):
        import torch

        D = xnew.shape[-1]
        xf = xnew.contiguous().reshape(-1, D)
        gxf = gx.contiguous().reshape(-1, D)
        gyf = gy.contiguous().reshape(-1, D)
        zf = z.contiguous().reshape(-1, D)
        rows = xf.shape[0]
        dx = torch.empty_like(xf)
        dz = torch.empty_like(zf)
        block = _next_pow2(D)
        rows_per = 16
        n_tiles = triton.cdiv(rows, rows_per)
        part = torch.empty((n_tiles, D), device=xnew.device, dtype=torch.float32)
        _add_silu_rmsnorm_bwd_kernel[(n_tiles,)](
            gxf, gyf, xf, zf, w, inv, dx, dz, part, rows, D,
            ROWS_PER=rows_per, BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        dw = part.sum(dim=0)
        return dx.reshape_as(xnew), dz.reshape_as(z), dw

    class FusedAddSiLURMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, residual, z, weight, eps):
            xnew, y, inv = add_silu_rmsnorm_forward(residual, z, weight, float(eps))
            ctx.save_for_backward(xnew, z, weight, inv)
            return xnew, y

        @staticmethod
        def backward(ctx, grad_xnew, grad_y):
            import torch

            xnew, z, weight, inv = ctx.saved_tensors
            if grad_xnew is None:
                grad_xnew = torch.zeros_like(xnew)
            if grad_y is None:
                grad_y = torch.zeros_like(xnew)
            dx, dz, dw = add_silu_rmsnorm_backward(
                grad_xnew, grad_y, xnew, z, weight, inv
            )
            return dx, dz, dw, None

    # ------------------------------------------------------------------
    # Fused SwiGLU activation: silu(gate) * up
    # ------------------------------------------------------------------
    @triton.jit
    def _silu_mul_fwd_kernel(
        gate_ptr, up_ptr, out_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-g))
        tl.store(out_ptr + offs, g * s * u, mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(
        go_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = 1.0 / (1.0 + tl.exp(-g))
        silu = g * s
        dgate = go * u * s * (1.0 + g * (1.0 - s))
        dup = go * silu
        tl.store(dgate_ptr + offs, dgate, mask=mask)
        tl.store(dup_ptr + offs, dup, mask=mask)

    def _next_pow2(n: int) -> int:
        p = 1
        while p < n:
            p *= 2
        return p

    def rmsnorm_forward(x, w, eps):
        import torch

        D = x.shape[-1]
        xf = x.contiguous().reshape(-1, D)
        rows = xf.shape[0]
        y = torch.empty_like(xf)
        inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
        block = _next_pow2(D)
        _rmsnorm_fwd_kernel[(rows,)](
            xf, w, y, inv, rows, D, float(eps),
            BLOCK=block, num_warps=4 if block <= 512 else 8,
        )
        return y.reshape_as(x), inv

    def rmsnorm_backward(grad_y, x, w, inv):
        import torch

        D = x.shape[-1]
        g = grad_y.contiguous().reshape(-1, D)
        xf = x.contiguous().reshape(-1, D)
        rows = xf.shape[0]
        dx = torch.empty_like(xf)
        block = _next_pow2(D)
        rows_per = 16
        n_tiles = triton.cdiv(rows, rows_per)
        part = torch.empty((n_tiles, D), device=x.device, dtype=torch.float32)
        _rmsnorm_bwd_kernel[(n_tiles,)](
            g, xf, w, inv, dx, part, rows, D,
            ROWS_PER=rows_per, BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        dw = part.sum(dim=0)
        return dx.reshape_as(grad_y), dw

    def add_rmsnorm_forward(residual, delta, w, eps):
        import torch

        D = residual.shape[-1]
        r = residual.contiguous().reshape(-1, D)
        d = delta.contiguous().reshape(-1, D)
        rows = r.shape[0]
        xnew = torch.empty_like(r)
        y = torch.empty_like(r)
        inv = torch.empty((rows,), device=residual.device, dtype=torch.float32)
        block = _next_pow2(D)
        _add_rmsnorm_fwd_kernel[(rows,)](
            r, d, w, xnew, y, inv, rows, D, float(eps),
            BLOCK=block, num_warps=4 if block <= 512 else 8,
        )
        return xnew.reshape_as(residual), y.reshape_as(residual), inv

    def add_rmsnorm_backward(gx, gy, xnew, w, inv):
        import torch

        D = xnew.shape[-1]
        xf = xnew.contiguous().reshape(-1, D)
        gxf = gx.contiguous().reshape(-1, D)
        gyf = gy.contiguous().reshape(-1, D)
        rows = xf.shape[0]
        dx = torch.empty_like(xf)
        block = _next_pow2(D)
        rows_per = 16
        n_tiles = triton.cdiv(rows, rows_per)
        part = torch.empty((n_tiles, D), device=xnew.device, dtype=torch.float32)
        _add_rmsnorm_bwd_kernel[(n_tiles,)](
            gxf, gyf, xf, w, inv, dx, part, rows, D,
            ROWS_PER=rows_per, BLOCK=block,
            num_warps=4 if block <= 512 else 8,
        )
        dw = part.sum(dim=0)
        return dx.reshape_as(xnew), dw

    class FusedAddRMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, residual, delta, weight, eps):
            xnew, y, inv = add_rmsnorm_forward(residual, delta, weight, float(eps))
            ctx.save_for_backward(xnew, weight, inv)
            return xnew, y

        @staticmethod
        def backward(ctx, grad_xnew, grad_y):
            import torch

            xnew, weight, inv = ctx.saved_tensors
            if grad_xnew is None:
                grad_xnew = torch.zeros_like(xnew)
            if grad_y is None:
                grad_y = torch.zeros_like(xnew)
            dx, dw = add_rmsnorm_backward(grad_xnew, grad_y, xnew, weight, inv)
            return dx, dx, dw, None

    def silu_mul_forward(gate, up):
        import torch

        gf = gate.contiguous()
        uf = up.contiguous()
        out = torch.empty_like(gf)
        n = gf.numel()
        block = 1024
        _silu_mul_fwd_kernel[(triton.cdiv(n, block),)](
            gf, uf, out, n, BLOCK=block, num_warps=4,
        )
        return out

    def silu_mul_backward(grad_out, gate, up):
        import torch

        go = grad_out.contiguous()
        gf = gate.contiguous()
        uf = up.contiguous()
        dgate = torch.empty_like(gf)
        dup = torch.empty_like(uf)
        n = gf.numel()
        block = 1024
        _silu_mul_bwd_kernel[(triton.cdiv(n, block),)](
            go, gf, uf, dgate, dup, n, BLOCK=block, num_warps=4,
        )
        return dgate, dup

    class FusedRMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, eps):
            y, inv = rmsnorm_forward(x, w, float(eps))
            ctx.save_for_backward(x, w, inv)
            return y

        @staticmethod
        def backward(ctx, grad_y):
            x, w, inv = ctx.saved_tensors
            dx, dw = rmsnorm_backward(grad_y, x, w, inv)
            return dx, dw, None

    class FusedSiLUMul(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate, up):
            out = silu_mul_forward(gate, up)
            ctx.save_for_backward(gate, up)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            gate, up = ctx.saved_tensors
            dgate, dup = silu_mul_backward(grad_out, gate, up)
            return dgate, dup

    @triton.jit
    def _transpose_kernel(
        x_ptr, out_ptr,
        M, N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        tile = tl.load(x_ptr + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
        out_mask = (rn[:, None] < N) & (rm[None, :] < M)
        tl.store(out_ptr + rn[:, None] * M + rm[None, :], tl.trans(tile), mask=out_mask)

    def transpose_2d(x):
        import torch

        M, N = x.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        bm = 32
        bn = 32
        _transpose_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
            x, out, M, N, BLOCK_M=bm, BLOCK_N=bn, num_warps=4,
        )
        return out

    class FusedLinearNN(torch.autograd.Function):
        """Linear ``y = x @ W.T`` executed as NN with a fast weight transpose.

        cuBLAS on the MX150 is ~10% faster for the NN form ``x @ WT`` than for
        the NT form PyTorch's Linear uses, but the parameter layout must stay
        ``[N, K]``. Forward builds a contiguous ``[K, N]`` transposed copy with
        a Triton tile transpose and runs one NN GEMM; backward uses the original
        ``W`` for ``grad_x`` (NN) and ``grad_y.T @ x`` for ``grad_W`` (the fastest
        layouts), so checkpoint/optimizer shapes are unchanged.
        """

        @staticmethod
        def forward(ctx, x, weight):
            import torch

            lead = tuple(x.shape[:-1])
            K = x.shape[-1]
            N = weight.shape[0]
            x2 = x.contiguous().reshape(-1, K)
            wt = transpose_2d(weight.contiguous())
            y = torch.mm(x2, wt)
            ctx.save_for_backward(x2, weight)
            ctx.x_shape = tuple(x.shape)
            ctx.n = N
            return y.reshape(*lead, N)

        @staticmethod
        def backward(ctx, grad_out):
            import torch

            x2, weight = ctx.saved_tensors
            N = ctx.n
            go2 = grad_out.contiguous().reshape(-1, N)
            # Keep the backward GEMMs in the same dtype as the forward: with
            # torch.compile's backward_pass_autocast='same_as_forward' the
            # traced backward would otherwise autocast these FP32 GEMMs to
            # FP16 while eager runs them in FP32.
            with _autocast_off(grad_out.device):
                gx = torch.mm(go2, weight) if ctx.needs_input_grad[0] else None
                gw = torch.mm(go2.t(), x2) if ctx.needs_input_grad[1] else None
            if gx is not None:
                gx = gx.reshape(ctx.x_shape)
            return gx, gw

    @triton.jit
    def _adamw_step_kernel(
        p_ptr, g_ptr, m_ptr, v_ptr,
        n, lr, wd, beta1, beta2, eps, bc1, bc2,
        clip_ptr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        clip = tl.load(clip_ptr)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32) * clip
        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        p = p * (1.0 - lr * wd)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        update = (m / bc1) / (tl.sqrt(v / bc2) + eps)
        p = p - lr * update
        tl.store(p_ptr + offs, p, mask=mask)
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

    def clipped_adamw_step(optimizer, parameters, max_norm):
        """Fused grad-norm clip + AdamW in Triton for CUDA FP32 parameters.

        Returns False without changing any state if the optimizer/parameters
        don't satisfy the assumptions (so callers can fall back to PyTorch).
        It preserves the exact AdamW state keys (step/exp_avg/exp_avg_sq) and
        param-group lr/weight_decay settings used by checkpoints.
        """
        import torch

        if not _HAVE_TRITON or not torch.cuda.is_available():
            return False
        try:
            if type(optimizer) is not torch.optim.AdamW:
                return False
            # Respect a monkeypatched/wrapped AdamW.step (tests simulate
            # skipped/no-op optimizer steps this way): only take the fused
            # path when the stock torch.optim.AdamW.step is installed.
            step_method = getattr(torch.optim.AdamW, "step", None)
            if not (
                callable(step_method)
                and getattr(step_method, "__module__", "") in {
                    "torch.optim.adam",
                    "torch.optim.adamw",
                }
                and getattr(step_method, "__name__", "") == "step"
            ):
                return False
        except Exception:  # noqa: BLE001
            return False
        active = []
        for group in optimizer.param_groups:
            for key in ("amsgrad", "maximize", "differentiable", "capturable"):
                if group.get(key, False):
                    return False
            if not group.get("decoupled_weight_decay", True):
                return False
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if (
                    not p.is_cuda
                    or p.dtype != torch.float32
                    or g.dtype != torch.float32
                    or not p.is_contiguous()
                ):
                    return False
                active.append(p)
        if not active:
            return False
        grads = [p.grad for p in active]
        if any(not g.is_contiguous() for g in grads):
            # Rare/non-contiguous gradients: contiguous copies are still used
            # for the norm, but avoid this path if any parameter is unusual.
            grads = [g.contiguous() for g in grads]
        norms = torch._foreach_norm(grads, 2.0)
        total_norm = torch.linalg.vector_norm(torch.stack(norms))
        clip_coef = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
        block = 1024
        for group in optimizer.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = optimizer.state[p]
                if not state:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step_t = state["step"]
                step_val = int(step_t.item()) + 1 if torch.is_tensor(step_t) else int(step_t) + 1
                state["step"] = torch.tensor(float(step_val), dtype=torch.float32)
                bc1 = 1.0 - beta1 ** step_val
                bc2 = 1.0 - beta2 ** step_val
                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                if not g.is_contiguous():
                    g = g.contiguous()
                n = p.numel()
                _adamw_step_kernel[(triton.cdiv(n, block),)](
                    p, g, m, v, n, lr, wd, beta1, beta2, eps, bc1, bc2,
                    clip_coef, BLOCK=block, num_warps=4,
                )
        return True


def triton_available() -> bool:
    return _HAVE_TRITON
