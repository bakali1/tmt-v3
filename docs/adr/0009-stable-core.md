# ADR-0009: Stable core - domain learning lands in store and adapters

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.3
- **Gate that locks it:** binding plan principle - enforced by review and by `core_version_hash` checks

## Context

If the core keeps absorbing every domain, old capabilities are overwritten and
every store key/centroid can go stale. The user's original idea is a stable core
plus MoE-like domain experts that accumulate memory terms. The frozen embedder
(ADR: D2) extends the same logic to the address space.

## Decision

Stable core. Domain learning lands in the store and adapters. Core changes are
rare, versioned releases with a full re-index of the store: checksummed
`core_version_hash`, and either every slot re-indexed or compatibility proven.

## Alternatives considered (rejected)

- **Fine-tune the core per domain.** Rejected: that is the overwrite failure the
  design exists to prevent, and it invalidates every stored key.
- **Freeze the core forever with no release path.** Rejected: saturation
  (expert cap hit, merge failures) is a real trigger; the release path exists
  but is gated on beating the incumbent on all rulers.

## Consequences

Expert packages and slots carry `core_version_hash` and `encoder_version_hash`;
transplants require both to match. Core releases are expensive (full replay
retrain candidate), so they are rare by construction.

## Evidence

None yet - principle, not measurement.
