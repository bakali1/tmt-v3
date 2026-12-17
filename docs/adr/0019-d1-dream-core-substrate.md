# ADR-0019: D1 - Dream-core substrate defaults to hybrid delta+window (Arm B)

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D1
- **Gate that locks it:** Phase 2 substrate bake-off + Phase 0 SM75 kernel gate

## Context

The verified structural flaw (§1.1): parallel blocks over the same raw embedding
build parallel EMA features of the input, not hierarchical depth, and only add -
nothing binds key to value. F4 adds that retention without readout is common.
The candidate replacement is a hybrid: delta-rule linear layers (content-
addressable state) plus sliding-window attention (exact local copy/recall).

## Decision

The canonical default is the hybrid delta+window core (Arm B): 12 layers at
`d_model=640`, pattern Δ Δ Δ W ×3, 9 delta-rule layers and 3 sliding-window
layers (window 512), RMSNorm and RoPE, SwiGLU.

The Phase 0 flip rule is part of this decision: if the chunkwise delta arm is
more than 2× slower than the window-transformer arm, or will not compile/run
FP16 on SM75, the default flips to a windowed transformer and delta becomes a
sequential-only arm - decided in Phase 0, not after GPU spend.

Kernel verdict on this machine: **PENDING** - no T4 is available here; the CPU
proxy and the exact T4 command are recorded by the kernel-bench worker.

## Alternatives considered (rejected)

- **Windowed transformer only (Arm A).** Reference arm; loses only if B beats it
  on bpb at acceptable speed and parity. Kept as the flip target.
- **Fixed-TMT0 (Arm C, previous-layer-feeds-state, wd-exempt log-spaced decays).**
  Kept as a bake-off arm; its trace-vs-BPTT exactness must be re-measured with
  cross-layer input (F7: exactness was a property of the shared-`enc` layout).
- **Byte-patch front-end.** Bounded arm only, if BPE finishes under budget.
- **JEPA-primary loss.** Rejected by F8 (plain CE was the optimum of the loss
  families tried).
- **Titans-in-weights as the primary store.** Rejected by F6 (address in state,
  table in weights, overwritten by new streams).

## Consequences

The default can flip on a Phase 0 measurement alone. Every arm is judged on the
same metrics (bpb primary; copy-at-lag/associative recall; train tok/s; MX150
inference tok/s + p99 + VRAM; parity errors), with a locked decision rule: best
bpb subject to the MX150 floor and parity gate; tie goes to the faster arm.

## Evidence

None yet - Phase 2 has not run; `results/kernel_bench.json` is pending.
