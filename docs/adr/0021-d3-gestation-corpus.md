# ADR-0021: D3 - Gestation corpus is a hash-pinned FineWeb-Edu sample + TinyStories slice

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D3
- **Gate that locks it:** pinned + decontaminated before Phase 3 (explicitly not a Phase 0 deliverable)

## Context

Gestation trains the home core from random init. It needs a named, reproducible corpus with licence provenance, and it must be clean against every probe and test domain - otherwise headroom is fake. The fork's committed corpora are exactly what the new repo refuses.

## Decision

Canonical default: FineWeb-Edu sampled subset (~1.2B tokens) plus a TinyStories train slice (early curriculum), fetched by script with a licence/provenance manifest. The snapshot is hash-pinned and decontaminated against every Phase-4/6 probe and test domain **before Phase 3 starts**. Zero corpus lines are committed.

## Alternatives considered (rejected)

- **Commit the corpus.** Rejected (ADR-0016): bloat, licence ambiguity, history that cannot be undone.
- **Use whatever text is on disk without a snapshot hash.** Rejected: results would not be reproducible and contamination could not be checked.
- **In-domain-only corpus.** Rejected by F10: in-domain wins do not transfer; the mixture and dilution are part of the design.
- **Pin the corpus in Phase 0.** Rejected by the F12 guard: Phase 0 is slim; pinning belongs just before gestation.

## Consequences

The corpus hash flows into every run card. Until the snapshot is pinned, no Phase 3 run may start. Contamination risk per domain is recorded, not assumed away.

## Evidence

None yet - no corpus has been fetched or pinned.
