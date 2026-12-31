"""Triton helpers for the sliding-window attention layer (CUDA FP32).

Fuses the QKV bias, interleaved RoPE and head layout into one pass in each
direction, producing the ``[B, T, H, D]`` layout consumed by the
memory-efficient attention kernel directly.
"""

from __future__ import annotations

try:  # pragma: no cover - exercised only where triton is installed
    import torch
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001  # pragma: no cover
    _HAVE_TRITON = False


if _HAVE_TRITON:

    @triton.jit
    def _qkv_rope_layout_fwd_kernel(
        qkv_ptr,
        bias_ptr,
        cos_ptr,
        sin_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        T,
        DM: tl.constexpr,
        HALF: tl.constexpr,
        P: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Bias + fp32 RoPE + [B,T,H,D] layout in one pass.

        The row of ``3 * DM`` elements is laid out as ``H`` consecutive heads of
        ``D = 2 * HALF`` elements, so every adjacent even/odd pair is one RoPE
        pair. Loading the row as contiguous ``(P, 2)`` pairs avoids the stride-2
        half loads/stores of the per-head formulation (measured ~1.35x faster on
        T4) while keeping the exact fp32 rotation math.
        """
        t = tl.program_id(0)
        b = tl.program_id(1)
        row = b * T + t
        in_base = row * (3 * DM)
        out_base = row * DM

        p = tl.arange(0, BLOCK)
        mask = p < P
        m2 = mask[:, None]
        pair2 = p[:, None] * 2 + tl.arange(0, 2)[None, :]
        local = p % HALF
        c = tl.load(cos_ptr + t * HALF + local, mask=mask, other=1.0)
        sn = tl.load(sin_ptr + t * HALF + local, mask=mask, other=0.0)

        xq = tl.load(qkv_ptr + in_base + pair2, mask=m2, other=0.0)
        xk = tl.load(qkv_ptr + in_base + DM + pair2, mask=m2, other=0.0)
        bq = tl.load(bias_ptr + pair2, mask=m2, other=0.0)
        bk = tl.load(bias_ptr + DM + pair2, mask=m2, other=0.0)
        qe, qo = tl.split(xq.to(tl.float32) + bq.to(tl.float32))
        ke, ko = tl.split(xk.to(tl.float32) + bk.to(tl.float32))
        qre = qe * c - qo * sn
        qro = qe * sn + qo * c
        kre = ke * c - ko * sn
        kro = ke * sn + ko * c
        tl.store(
            q_ptr + out_base + pair2,
            tl.join(qre, qro).to(q_ptr.dtype.element_ty),
            mask=m2,
        )
        tl.store(
            k_ptr + out_base + pair2,
            tl.join(kre, kro).to(k_ptr.dtype.element_ty),
            mask=m2,
        )

        xv = tl.load(qkv_ptr + in_base + 2 * DM + pair2, mask=m2, other=0.0)
        bv = tl.load(bias_ptr + 2 * DM + pair2, mask=m2, other=0.0)
        tl.store(
            v_ptr + out_base + pair2,
            (xv.to(tl.float32) + bv.to(tl.float32)).to(v_ptr.dtype.element_ty),
            mask=m2,
        )

    @triton.jit
    def _qkv_rope_layout_bwd_kernel(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        cos_ptr,
        sin_ptr,
        gqkv_ptr,
        T,
        DM: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        H_PAD: tl.constexpr,
        HALF_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
    ):
        t = tl.program_id(0)
        b = tl.program_id(1)
        row = b * T + t
        in_base = row * DM
        out_base = row * (3 * DM)

        h2 = tl.arange(0, H_PAD)[:, None]
        j = tl.arange(0, HALF_PAD)[None, :]
        mask_qk = (h2 < H) & (j < HALF)
        qk_off = h2 * D + 2 * j

        dqe = tl.load(dq_ptr + in_base + qk_off, mask=mask_qk, other=0.0)
        dqo = tl.load(dq_ptr + in_base + qk_off + 1, mask=mask_qk, other=0.0)
        dke = tl.load(dk_ptr + in_base + qk_off, mask=mask_qk, other=0.0)
        dko = tl.load(dk_ptr + in_base + qk_off + 1, mask=mask_qk, other=0.0)
        c = tl.load(cos_ptr + t * HALF + j, mask=(j < HALF), other=1.0)
        s = tl.load(sin_ptr + t * HALF + j, mask=(j < HALF), other=0.0)
        gqe = dqe * c + dqo * s
        gqo = -dqe * s + dqo * c
        gke = dke * c + dko * s
        gko = -dke * s + dko * c
        tl.store(gqkv_ptr + out_base + qk_off, gqe, mask=mask_qk)
        tl.store(gqkv_ptr + out_base + qk_off + 1, gqo, mask=mask_qk)
        tl.store(gqkv_ptr + out_base + DM + qk_off, gke, mask=mask_qk)
        tl.store(gqkv_ptr + out_base + DM + qk_off + 1, gko, mask=mask_qk)

        d = tl.arange(0, D_PAD)[None, :]
        mask_v = (h2 < H) & (d < D)
        v_off = h2 * D + d
        gv = tl.load(dv_ptr + in_base + v_off, mask=mask_v, other=0.0)
        tl.store(gqkv_ptr + out_base + 2 * DM + v_off, gv, mask=mask_v)

    def _pow2(n: int) -> int:
        return 1 << (int(n) - 1).bit_length()

    def _fwd(qkv, bias, cos, sin):
        b, t, three_dm = qkv.shape
        dm = three_dm // 3
        half = cos.shape[1]
        d = 2 * half
        h = dm // d
        q = torch.empty((b, t, h, d), device=qkv.device, dtype=qkv.dtype)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        p = dm // 2
        block = _pow2(p)
        _qkv_rope_layout_fwd_kernel[(t, b)](
            qkv,
            bias,
            cos,
            sin,
            q,
            k,
            v,
            t,
            DM=dm,
            HALF=half,
            P=p,
            BLOCK=block,
            num_warps=4,
        )
        return q, k, v

    def _bwd(dq, dk, dv, cos, sin, with_gbias=False):
        b, t, h, d = dq.shape
        dm = h * d
        half = cos.shape[1]
        gqkv = torch.empty((b, t, 3 * dm), device=dq.device, dtype=dq.dtype)
        p = dm // 2
        block = _pow2(p)
        if with_gbias and t % 8 == 0:
            bt = 16 if t % 16 == 0 else 8
            rows = b * (t // bt)
            # Partial sums stay fp32 even for half inputs so the reduced bias
            # gradient keeps full precision (no-op on the fp32 fast path).
            partial = torch.empty((rows, 3 * dm), device=dq.device, dtype=torch.float32)
            _qkv_rope_layout_bwd_grad_kernel[(t // bt, b)](
                dq,
                dk,
                dv,
                cos,
                sin,
                gqkv,
                partial,
                t,
                DM=dm,
                HALF=half,
                P=p,
                BLOCK=block,
                BT=bt,
                num_warps=4,
            )
            # torch's reduction is ~10x faster than a single-block Triton loop
            # over the partial rows on this shape.
            gb = partial.sum(dim=0)
            return gqkv, gb
        # Fallback without bias grad (or sequence length not divisible by 8).
        hp = _pow2(h)
        halfp = _pow2(half)
        dp = _pow2(d)
        _qkv_rope_layout_bwd_kernel[(t, b)](
            dq,
            dk,
            dv,
            cos,
            sin,
            gqkv,
            t,
            DM=dm,
            H=h,
            D=d,
            HALF=half,
            H_PAD=hp,
            HALF_PAD=halfp,
            D_PAD=dp,
            num_warps=4,
        )
        return gqkv, None

    @triton.jit
    def _qkv_rope_layout_bwd_grad_kernel(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        cos_ptr,
        sin_ptr,
        gqkv_ptr,
        gb_partial_ptr,
        T,
        DM: tl.constexpr,
        HALF: tl.constexpr,
        P: tl.constexpr,
        BLOCK: tl.constexpr,
        BT: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        b = tl.program_id(1)
        p = tl.arange(0, BLOCK)
        mask = p < P
        m2 = mask[:, None]
        pair2 = p[:, None] * 2 + tl.arange(0, 2)[None, :]
        local = p % HALF
        aq = tl.zeros((BLOCK, 2), dtype=tl.float32)
        ak = tl.zeros((BLOCK, 2), dtype=tl.float32)
        av = tl.zeros((BLOCK, 2), dtype=tl.float32)
        out_ty = gqkv_ptr.dtype.element_ty

        for k in tl.static_range(0, BT):
            t = pid_t * BT + k
            row = b * T + t
            in_base = row * DM
            out_base = row * (3 * DM)
            c = tl.load(cos_ptr + t * HALF + local, mask=mask, other=1.0)
            sn = tl.load(sin_ptr + t * HALF + local, mask=mask, other=0.0)
            xdq = tl.load(dq_ptr + in_base + pair2, mask=m2, other=0.0)
            xdk = tl.load(dk_ptr + in_base + pair2, mask=m2, other=0.0)
            dqe, dqo = tl.split(xdq.to(tl.float32))
            dke, dko = tl.split(xdk.to(tl.float32))
            gqe = dqe * c + dqo * sn
            gqo = -dqe * sn + dqo * c
            gke = dke * c + dko * sn
            gko = -dke * sn + dko * c
            gq = tl.join(gqe, gqo)
            gk = tl.join(gke, gko)
            tl.store(gqkv_ptr + out_base + pair2, gq.to(out_ty), mask=m2)
            tl.store(gqkv_ptr + out_base + DM + pair2, gk.to(out_ty), mask=m2)
            xdv = tl.load(dv_ptr + in_base + pair2, mask=m2, other=0.0)
            gv = xdv.to(tl.float32)
            tl.store(gqkv_ptr + out_base + 2 * DM + pair2, xdv, mask=m2)
            aq += gq
            ak += gk
            av += gv

        pbase = (b * (T // BT) + pid_t) * (3 * DM)
        tl.store(gb_partial_ptr + pbase + pair2, aq, mask=m2)
        tl.store(gb_partial_ptr + pbase + DM + pair2, ak, mask=m2)
        tl.store(gb_partial_ptr + pbase + 2 * DM + pair2, av, mask=m2)

    class QKVBiasRoPELayout(torch.autograd.Function):
        """QKV bias + interleaved FP32 RoPE + ``[B,T,H,D]`` layout fusion."""

        @staticmethod
        def forward(ctx, qkv, bias, cos, sin):
            qkv = qkv.contiguous()
            bias = bias.contiguous()
            cos = cos.contiguous()
            sin = sin.contiguous()
            q, k, v = _fwd(qkv, bias, cos, sin)
            ctx.save_for_backward(cos, sin)
            ctx.bias_dtype = bias.dtype
            return q, k, v

        @staticmethod
        def backward(ctx, dq, dk, dv):
            cos, sin = ctx.saved_tensors
            dq = dq.contiguous()
            dk = dk.contiguous()
            dv = dv.contiguous()
            need_b = ctx.needs_input_grad[1]
            gqkv, gb = _bwd(dq, dk, dv, cos, sin, with_gbias=need_b)
            if need_b and gb is None:
                gb = gqkv.view(-1, gqkv.shape[-1]).sum(dim=0)
            if need_b and gb.dtype != ctx.bias_dtype:
                gb = gb.to(ctx.bias_dtype)
            return gqkv, gb, None, None


def triton_available() -> bool:
    return _HAVE_TRITON and torch.cuda.is_available()
