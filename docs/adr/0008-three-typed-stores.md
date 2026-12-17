# ADR-0008: Three typed stores - never one masquerading as another

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.2
- **Gate that locks it:** binding plan principle - enforced by review and store/format invariant tests

## Context

F6's causal account is the warning: the recurrent state carries the address
while the weights carry a table, and a new stream overwrites the table. The
fork's capacity gains did not produce readout (F4). Mixing "memory" into one
undifferentiated blob is how a system loses the ability to tell which mechanism
failed.

## Decision

Three typed stores, never letting one masquerade as another:

- **working state** - bounded KV window plus delta-rule state matrices, per
  session, no learning;
- **episodic slots** - disk table plus index, raw text payloads, frozen-embedder
  keys, append-only, written at wake;
- **expert adapters** - checkpointed LoRA packages, written only by sleep after
  ruler gates.

## Alternatives considered (rejected)

- **One "memory" store for everything.** Rejected: it hides whether a gain came
  from retrieval, recurrence, or weights, and rollback cannot separate them.
- **Weights as the primary store (Titans-in-weights).** Rejected as primary
  (F6); it remains only a substrate-component comparison.

## Consequences

Every report separates RETAIN core-only / +store / +experts, and a store write
can never silently become a weight update (wake is read-only, ADR-0007). The
cost is bookkeeping: three lifecycles, three manifests.

## Evidence

None yet - principle, not measurement.
