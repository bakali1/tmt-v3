# ADR-0012: Capacity is budgeted arithmetically before sizing

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.6
- **Gate that locks it:** binding plan principle - the §11 arithmetic checksum is gated by `tests/test_config.py`

## Context

The fork's failure mode included confident wrong numbers from instrument bugs
(F12), and consumer hardware punishes un-budgeted designs late (VRAM cliffs on
the MX150, p99 latency). Slots, rank, experts, context and VRAM/latency must be
declared as arithmetic before anything is sized or trained.

## Decision

Capacity is budgeted arithmetically before sizing: slots, rank, experts,
context, VRAM and latency are numbers in the config, and the arithmetic is
gated by tests (the §11 checksum table). A count that is not in the config is
not a budget.

## Alternatives considered (rejected)

- **Size first, check later.** Rejected: it discovers the cliff on the target
  device, after spend.
- **Keep budgets in prose.** Rejected: prose drifts; a test fails.

## Consequences

Changing any shape field forces the checksum tests to be recomputed, and the
config validator rejects arithmetically inconsistent combinations. The numbers
are plan-level arithmetic, not measurements of a built model - they bound the
design, they do not prove it.

## Evidence

`tests/test_config.py` recomputes the §11 checksum from the shape fields; the
D5 ADR records where the rounded plan numbers and the exact shape arithmetic
differ.
