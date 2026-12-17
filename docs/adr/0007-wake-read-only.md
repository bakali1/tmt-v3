# ADR-0007: Wake is read-only

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.1
- **Gate that locks it:** binding plan principle - enforced by review and by the wake/sleep tests

## Context

A continual learner that updates weights while serving cannot be audited,
rolled back, or attributed: a bad interaction becomes a permanent weight
change. The fork's readout failures (F4) and the overwrite diagnosis (F6) both
say the serving path is where learning must *not* happen silently.

## Decision

Wake is read-only. No weight updates on the serving path. Wake writes only
append-only logs/slots (tagged) and surprise buffers. All parametric learning
happens in sleep (consolidation), behind rulers and snapshots.

## Alternatives considered (rejected)

- **Online weight updates during serving.** Rejected: unrollbackable,
  unauditable, and it mixes the three stores (working state, episodic slots,
  expert adapters) that must stay typed.
- **Cache-only writes with periodic silent flushes.** Rejected: that is an
  unlogged weight update with extra steps.

## Consequences

Every wake interaction is reproducible from (checkpoint, store high-water mark,
log). Surprise and failure signals are data for the next sleep cycle, not
gradients. Wake latency budgets stay bounded because nothing trains.

## Evidence

None yet - principle, not measurement.
