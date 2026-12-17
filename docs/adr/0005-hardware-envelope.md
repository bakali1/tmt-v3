# ADR-0005: Hardware envelope - T4 training, CPU rulers, MX150 wake

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §0.4
- **Gate that locks it:** n/a - locked user decision (TMT-UNIFIED-PLAN.md §0); Phase 0 hardware probe pins the profile

## Context

The system must be provable on consumer hardware: about 50 T4 GPU-hours per
month, a CPU, and an occasional MX150 for wake inference. The precision matrix
matters because T4 is Turing (SM75): FP16 tensor cores only, no BF16/TF32
hardware, and FlashAttention-2 is unsupported. The MX150 is Pascal (SM61):
FP32 only, no usable FP16.

## Decision

The hardware envelope is ~50 T4 GPU-h/month plus CPU plus an occasional MX150,
with the 2 GB fallback profile included. The on-machine variant is pinned in
Phase 0, and the precision matrix of §5 applies (T4: FP16 AMP + GradScaler with
FP32 master weights and FP32 norms/RoPE/softmax/loss/delta state/keys/inversions;
MX150: FP32; CPU: FP32).

Recorded on-machine fact (Phase 0, `nvidia-smi`): NVIDIA GeForce MX150,
4096 MiB of VRAM → the **4 GB profile** is pinned; driver 580.178.04. The
2 GB profile stays defined as a fallback for a different machine.

Recorded pending fact: the T4/SM75 kernel verdict is **PENDING** - no T4 is
available on this machine, so the Phase 0 kernel microbenchmark records the CPU
proxy plus the exact T4 command to run. It is not a result and must not be read
as one.

## Alternatives considered (rejected)

- **Assume the MX150 is the 2 GB variant.** Rejected: the on-machine probe
  reports 4096 MiB.
- **Use BF16 or TF32 on the T4.** Rejected: not available on Turing; emulated
  BF16 is a trap (§5).
- **Use FP16 on the MX150.** Rejected: Pascal FP16 is crippled; FP32 is the
  profile.
- **Wait for a T4 to decide Phase 0.** Rejected: CPU-first gates must not block
  on GPU access; the T4 run is recorded as pending with its command.

## Consequences

Latency and VRAM budgets are written for the 4 GB MX150 profile (weights +
embedder + keys + KV + adapters ≤ ~1.2 GB) and re-checked against the 2 GB
fallback (25k resident keys). Kernel conclusions stay pending until someone
runs the recorded T4 command.

## Evidence

None yet - the kernel microbenchmark artefact (`results/kernel_bench.json`) is
owned by another worker; this ADR records only the envelope and the pending
verdict.
