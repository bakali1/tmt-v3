# TMT0 state linearity: is the recurrence parallel-scan eligible?

Memo (D2.1), read-only analysis of HEAD `ab9a3cc`. Sources: `src/tmt3/core/tmt0_block.py`,
`src/tmt3/core/decode.py`, `src/tmt3/train/pretrain.py` (`ArmModel`; there is no
`src/tmt3/model/` package at this HEAD), `tests/test_tmt0_block.py`,
`tests/test_decode.py`, `results/bakeoff.json` numbers as recorded in `RESULTS.md` row 72.

## The exact recurrence in the code

Forward (`tmt0_block.py:386-406`):

```
a     = sigmoid(decay)                     # :398  decay in R^D, a parameter, constant over t
s_0   = state_in  (or 0)                   # :365-376, :399
s_t   = a ⊙ s_{t-1} + x_t                  # :403
y_t   = SiLU( LN(s_t; g, b) @ W^T )        # :404 -> :378-383
                                          #   LN :380, GEMM :382, SiLU :383
```

Trace path (`:409-443`) uses the same values with the graph cut each step (`prev = s.detach()`,
`:427`) and the decay eligibility trace `dt_t = a*dt_{t-1} + a*(1-a)*s_{t-1}` (`:429`).

## Term-by-term classification

| term | code | class |
|---|---|---|
| `a ⊙ s_{t-1}` | `:398`, `:403` | **linear**, diagonal, time-invariant transition `A = diag(a)`; `a` depends only on the parameter `decay`, never on `s` or `x` (no state-dependent gating) |
| `+ x_t` | `:403` | affine additive input, independent of the state |
| `LN(s_t)` | `:380` | nonlinear, but a positionwise **output** map: no path from `y_t` back into `s_{t+1}` |
| `@ W^T`, `SiLU` | `:382-383` | nonlinear, positionwise output map |
| `sigmoid(decay)` | `:398` | parameter transform, computed once outside the loop |

## Verdict

**LINEAR state transition -> parallel-scan / chunkwise eligible.** The state map is a
first-order diagonal linear recurrence (an LTI diagonal SSM / per-dimension EMA):

```
s_t = a^t ⊙ s_0 + Σ_{k=1..t} a^(t-k) ⊙ x_k
```

Associative scan operator on pairs `(p, q)`: `(p1,q1) ∘ (p2,q2) = (p1*p2, p2*q1 + q2)`,
with `(p_t, q_t) = (a, x_t)`; the prefix yields `s_t`. The backward adjoint
`ds_{t-1} = a ⊙ ds_t + dL/dy_t · dy_t/ds_t` (and the `dt` trace at `:429`) is linear too.
The LayerNorm + GEMM + SiLU are nonlinear only *after* the scan: they can be applied to
all `s_t` in one batched `[B,T,D]` pass and do not force a fused sequential loop.
Tests already pin the linear identity: zero input decays the state exactly as `a^T`
(`tests/test_tmt0_block.py:115-119`), and state carry equals the full-sequence run
(`:152-165`).

## Work if the readout is hoisted out of the time loop

Hoisting `LN(s_t) @ W^T` (+ SiLU) means materializing `S = [s_0..s_T]` and doing one
batched LN, one `[B*T, D] @ [D, D]` GEMM and one SiLU. Per token per layer, forward FLOPs:

- state update: `2D` = 1,280 at `D = 640` (one mul + one add)
- readout: `2D^2` GEMM = 819,200, plus LN ~6D ~ 3.8k and SiLU ~5D ~ 3.2k -> ~826k
- readout share **99.85 %**; state share 0.15 %

Bake-off shape `B=8, T=1024, L=12, D=640`: 12,288 block-steps per forward. Measured
tmt0 **976.2 tok/s** vs window **17,565 tok/s** (`RESULTS.md:72`) = **18.0x** slower;
at 8,192 tokens/step that is 8.39 s/step = **0.683 ms per block-step** (fwd+bwd).

After hoisting, the sequential chain keeps only `2D` fwd and ~`3D` bwd per block-step:
2-3 eager elementwise kernels on `[B,D]` plus autograd/Python overhead. At ~5-10 µs per
launch and ~10 µs per iteration that is ~25-60 µs per block-step, i.e. **0.31-0.74 s/step
for the state chain vs 8.39 s now**. Expected arm speedup **5-15x** -> roughly
**5,000-15,000 tok/s**. That narrows the gap to window from 18x to ~1.2-3.5x but does
**not reliably close it**: the residual is still 1,024 sequential iterations per layer in
forward and backward.

**Hoisting alone cannot guarantee the gap closes** because it removes FLOPs, not sequential
depth. The linearity permits the definitive fix: a chunkwise form (chunk `C=64` -> 16
sequential chunk carries per layer, 192/forward instead of 12,288) or a log-depth
associative scan. That makes the arm bound by the MLP + the batched readout GEMM, i.e.
window-class speed. Caveats: the range assumes eager PyTorch (a fused Triton scan changes
the constants); the readout stays FP32 by contract (`:55-56`, `:381-382`); hoisting is
numerically exact up to reduction order; `S` costs `B*T*D*4` = 20.9 MB per layer FP32.
