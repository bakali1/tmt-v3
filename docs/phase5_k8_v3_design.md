# Phase 5 K=8 sequential design and CE ruler v3

**UNLAUNCHED / AWAITING MORNING GO · 0.00 paid Colab CU**

Use the first 5, 6 or 7 stages of the following sequence. Reserve slot 1 for
FW replay and synth throughout. Lock each task centroid and freeze its adapter
at stage end. Reject stages beyond the preregistered count before routing,
including T8 at full capacity.

| Task | T1 | T2 | T3 | T4 | T5 | T6 | T7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Expected slot | 0 | 2 | 3 | 4 | 5 | 6 | 7 |

All eight adapters use rank 12 and alpha 24.0. At split layer 6 each costs
783,360 parameters. Including replay, 5/6/7 tasks occupy 4,700,160 / 5,483,520 /
6,266,880 parameters. ADR-0027 counts all resident slots, including spares,
so every design uses 6,266,880 / 49,362,560 = 12.70% (cap 15%).

CPU checks use orthogonal synthetic keys and AdamW updates. Require zero
routing flips on prior probes, frozen max absolute difference 0.0 and zero
unused adapter deltas (initialized A, zero B). These checks cover the prep
contract only. The existing three-task runner is unchanged.

## Measurement

Preregister 16–32 disjoint v3 slices per domain, each with one context byte
and 20,000 scored bytes. Require at least N × 20,001 + 20,000 bytes per
domain. Report CE with standard error and the order-8 baseline. Check full
training bytes for overlap (#82). Reject boundary matches of at least 128 B
and interior matches of at least 512 B. For T0 reuse (#75), import no cached
NLLs if `per_slice_nll_sha256` is absent, invalid or mismatched, including
within-domain swaps that preserve the mean.

## Hypothesis ledger

Read-only audit of `experiments.sqlite` on 2026-12-31 found I-07, I-08 and
I-08v2 **KILLED / DO NOT RERUN**. Both surviving candidates remain unproven
at 50M and await morning approval.

- I-21+I-16 — rare-byte anchoring and upweighting.
- I-18 — short 64 B / 1024 B prefix routing.
