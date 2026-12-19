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
        in_base = row * (3 * DM)
        out_base = row * DM

        h2 = tl.arange(0, H_PAD)[:, None]
        j = tl.arange(0, HALF_PAD)[None, :]
        mask_qk = (h2 < H) & (j < HALF)
        qk_off = h2 * D + 2 * j

        qe = tl.load(qkv_ptr + in_base + qk_off, mask=mask_qk, other=0.0)
        qo = tl.load(qkv_ptr + in_base + qk_off + 1, mask=mask_qk, other=0.0)
        ke = tl.load(qkv_ptr + in_base + DM + qk_off, mask=mask_qk, other=0.0)
        ko = tl.load(qkv_ptr + in_base + DM + qk_off + 1, mask=mask_qk, other=0.0)
        bqe = tl.load(bias_ptr + qk_off, mask=mask_qk, other=0.0)
        bqo = tl.load(bias_ptr + qk_off + 1, mask=mask_qk, other=0.0)
        bke = tl.load(bias_ptr + DM + qk_off, mask=mask_qk, other=0.0)
        bko = tl.load(bias_ptr + DM + qk_off + 1, mask=mask_qk, other=0.0)
        qe = qe + bqe
        qo = qo + bqo
        ke = ke + bke
        ko = ko + bko

        c = tl.load(cos_ptr + t * HALF + j, mask=(j < HALF), other=1.0)
        s = tl.load(sin_ptr + t * HALF + j, mask=(j < HALF), other=0.0)
        qro_e = qe * c - qo * s
        qro_o = qe * s + qo * c
        kro_e = ke * c - ko * s
        kro_o = ke * s + ko * c
        tl.store(q_ptr + out_base + qk_off, qro_e, mask=mask_qk)
        tl.store(q_ptr + out_base + qk_off + 1, qro_o, mask=mask_qk)
        tl.store(k_ptr + out_base + qk_off, kro_e, mask=mask_qk)
        tl.store(k_ptr + out_base + qk_off + 1, kro_o, mask=mask_qk)

        d = tl.arange(0, D_PAD)[None, :]
        mask_v = (h2 < H) & (d < D)
        v_off = h2 * D + d
        vv = tl.load(qkv_ptr + in_base + 2 * DM + v_off, mask=mask_v, other=0.0)
        vb = tl.load(bias_ptr + 2 * DM + v_off, mask=mask_v, other=0.0)
        tl.store(v_ptr + out_base + v_off, vv + vb, mask=mask_v)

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
        hp = _pow2(h)
        halfp = _pow2(half)
        dp = _pow2(d)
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
            H=h,
            D=d,
            HALF=half,
            H_PAD=hp,
            HALF_PAD=halfp,
            D_PAD=dp,
            num_warps=4,
        )
        return q, k, v

    def _bwd(dq, dk, dv, cos, sin, with_gbias=False):
        b, t, h, d = dq.shape
        dm = h * d
        half = cos.shape[1]
        gqkv = torch.empty((b, t, 3 * dm), device=dq.device, dtype=dq.dtype)
        hp = _pow2(h)
        halfp = _pow2(half)
        dp = _pow2(d)
        if with_gbias and t % 8 == 0:
            bt = 8
            rows = b * (t // bt)
            partial = torch.empty((rows, 3 * dm), device=dq.device, dtype=dq.dtype)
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
                H=h,
                D=d,
                HALF=half,
                H_PAD=hp,
                HALF_PAD=halfp,
                D_PAD=dp,
                BT=bt,
                num_warps=4,
            )
            gb = torch.empty((3 * dm,), device=dq.device, dtype=dq.dtype)
            _reduce_rows_kernel[(triton.cdiv(3 * dm, 128),)](
                partial, gb, rows, 3 * dm, BLOCK_C=128, num_warps=4
            )
            return gqkv, gb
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
        H: tl.constexpr,
        D: tl.constexpr,
        HALF: tl.constexpr,
        H_PAD: tl.constexpr,
        HALF_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
        BT: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        b = tl.program_id(1)
        h2 = tl.arange(0, H_PAD)[:, None]
        j = tl.arange(0, HALF_PAD)[None, :]
        mask_qk = (h2 < H) & (j < HALF)
        qk_off = h2 * D + 2 * j
        d = tl.arange(0, D_PAD)[None, :]
        mask_v = (h2 < H) & (d < D)
        v_off = h2 * D + d

        aqe = tl.zeros((H_PAD, HALF_PAD), dtype=tl.float32)
        aqo = tl.zeros((H_PAD, HALF_PAD), dtype=tl.float32)
        ake = tl.zeros((H_PAD, HALF_PAD), dtype=tl.float32)
        ako = tl.zeros((H_PAD, HALF_PAD), dtype=tl.float32)
        av = tl.zeros((H_PAD, D_PAD), dtype=tl.float32)

        for k in tl.static_range(0, BT):
            t = pid_t * BT + k
            row = b * T + t
            in_base = row * DM
            out_base = row * (3 * DM)
            dqe = tl.load(dq_ptr + in_base + qk_off, mask=mask_qk, other=0.0)
            dqo = tl.load(dq_ptr + in_base + qk_off + 1, mask=mask_qk, other=0.0)
            dke = tl.load(dk_ptr + in_base + qk_off, mask=mask_qk, other=0.0)
            dko = tl.load(dk_ptr + in_base + qk_off + 1, mask=mask_qk, other=0.0)
            c = tl.load(cos_ptr + t * HALF + j, mask=(j < HALF), other=1.0)
            sn = tl.load(sin_ptr + t * HALF + j, mask=(j < HALF), other=0.0)
            gqe = dqe * c + dqo * sn
            gqo = -dqe * sn + dqo * c
            gke = dke * c + dko * sn
            gko = -dke * sn + dko * c
            tl.store(gqkv_ptr + out_base + qk_off, gqe, mask=mask_qk)
            tl.store(gqkv_ptr + out_base + qk_off + 1, gqo, mask=mask_qk)
            tl.store(gqkv_ptr + out_base + DM + qk_off, gke, mask=mask_qk)
            tl.store(gqkv_ptr + out_base + DM + qk_off + 1, gko, mask=mask_qk)
            gv = tl.load(dv_ptr + in_base + v_off, mask=mask_v, other=0.0)
            tl.store(gqkv_ptr + out_base + 2 * DM + v_off, gv, mask=mask_v)
            aqe = aqe + gqe
            aqo = aqo + gqo
            ake = ake + gke
            ako = ako + gko
            av = av + gv

        pbase = (b * (T // BT) + pid_t) * (3 * DM)
        tl.store(gb_partial_ptr + pbase + qk_off, aqe, mask=mask_qk)
        tl.store(gb_partial_ptr + pbase + qk_off + 1, aqo, mask=mask_qk)
        tl.store(gb_partial_ptr + pbase + DM + qk_off, ake, mask=mask_qk)
        tl.store(gb_partial_ptr + pbase + DM + qk_off + 1, ako, mask=mask_qk)
        tl.store(gb_partial_ptr + pbase + 2 * DM + v_off, av, mask=mask_v)

    @triton.jit
    def _reduce_rows_kernel(partial_ptr, out_ptr, ROWS, COLS, BLOCK_C: tl.constexpr):
        pid = tl.program_id(0)
        cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < COLS
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for r in range(0, ROWS):
            acc += tl.load(partial_ptr + r * COLS + cols, mask=mask, other=0.0)
        tl.store(out_ptr + cols, acc, mask=mask)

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
            return gqkv, gb, None, None


def triton_available() -> bool:
    return _HAVE_TRITON and torch.cuda.is_available()
