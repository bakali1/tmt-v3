# ADR-0023: D5 - Core size ~54M prepend-only / ~58M with cross-attention at d_ff=1280

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D5
- **Gate that locks it:** Phase 2 decision

## Context

The reference core is 12 layers, `d_model=640`, tied BPE-8k embeddings, RMSNorm,
SwiGLU, RoPE. The plan's §11 checksum quotes ~54M without cross-attention and
~58M with it, and the expert cap (D9) is a fraction of the core count, so the
core size must be recorded precisely enough to audit the cap.

## Decision

Canonical default: the reference core at `d_ff=1280` - ~54M prepend-only, ~58M
with memory cross-attention. `d_ff=1728` is rejected as oversized.

## Recorded arithmetic discrepancy (honest record, not a measurement)

The config worker's shape arithmetic - gated in `tests/test_config.py`, derived
only from shape fields - lands at:

- prepend-only: **54,406,400 params = 54.41M** versus the plan's ~54M
  (+0.75%, inside the 2% total tolerance);
- with cross-attention: **57,555,968 = 57.56M** versus ~58M (-0.77%, inside 2%);
- cross-attention component: **3,149,568 = 3.15M** versus the plan's rounded
  ~3.4M - a ~7.4% difference, inside the stated 10% component tolerance.

The cross-attention gap exists because ~3.4M was a rounded estimate; the shape
formula counts query-to-cached-key, keys, values, output projection and gate in
384-d key space. No gate is affected, but ~3.4M must not be quoted as exact.

These are arithmetic over the reference shape, not measurements of a built
model; the plan's own numbers are rounded to roughly three significant figures.
For completeness: the plan quotes ~70M for the rejected `d_ff=1728` variant; the
same shape formula gives ~68M. The variant is rejected either way and no gate
depends on its exact value.

## Alternatives considered (rejected)

- **`d_ff=1728` (~70M as quoted):** rejected - more MLP capacity without a mechanism gain, and it pushes the MX150/T4 budget for no proven benefit.
- **A 100-150M home core:** rejected - that size is the Track M mechanism-proof core, not the consumer device target the system must live on.

## Consequences

The 15% expert cap is checked against both core variants (D9). Any shape change
forces the checksum tests to be recomputed. Phase 2 locks the variant.

## Evidence

`tests/test_config.py::test_core_parameter_checksum` (committed, shape-derived);
no built model exists yet.
