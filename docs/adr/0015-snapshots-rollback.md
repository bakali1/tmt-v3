# ADR-0015: Snapshots and rollback everywhere

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.9
- **Gate that locks it:** binding plan principle - enforced by the checkpoint-hub gates

## Context

A sleep cycle changes both weights and store visibility (promotions, evictions,
tombstones). A weights-only checkpoint cannot reproduce the prior state: rollback
would restore the model but not what it could see. Interruptible T4 sessions make
snapshots the normal case, not an emergency.

## Decision

Every promotion writes an immutable checkpoint plus a manifest pinning weights,
optimizer/RNG, stream position, **store high-water mark** (`store_hwm`, max
slot_id), `tombstone_log_hash` and `archive_manifest_hash`. Rollback restores
weights and store visibility together, in one command.

## Alternatives considered (rejected)

- **Weights-only checkpoints.** Rejected: rollback after eviction would silently
  disagree with the store.
- **Mutable "latest" checkpoints.** Rejected: no audit trail, no reproducibility.
- **Manually reconstructed rollback.** Rejected: error-prone exactly when needed.

## Consequences

Checkpoints are bigger and every promotion pays the manifest cost. Resume
determinism (optimizer + RNG + stream position) is gated, and a mismatched
`store_hwm` must be rejected by the hub.

## Evidence

`tests/test_checkpoint_hub.py` (another worker's path) gates tamper rejection and
resume determinism; no run has produced a real manifest yet.
