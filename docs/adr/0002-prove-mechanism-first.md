# ADR-0002: Prove the mechanism first, then run long

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §0.1
- **Gate that locks it:** n/a - locked user decision (TMT-UNIFIED-PLAN.md §0)

## Context

The fork's first trained CL arm acquired but did not retain and regressed CE
(F5), and its predecessor cycle produced many proxy verdicts without a goal
verdict (F12). A long run before the mechanism is proven would spend the
scarcest resource - T4 hours and solo-author time - on a system whose core loop
is still unvalidated, and a long run is expensive to roll back.

## Decision

Prove the mechanism first, then run long. No long run starts before a
compressed-life proof on a pretrained core (Phase 4M) and a repeated proof on
the home core (Phase 4S). The long living run (Phase 6) is funded only after
those proofs and the mechanism phases.

## Alternatives considered (rejected)

- **Start the long life run early and let it organically surface the
  mechanism.** Rejected: without a proof you cannot tell a mechanism failure
  from a plumbing failure, and the run cannot be rolled back cheaply.
- **Skip the compressed-life proof and go straight to Phase 6 after gestation.**
  Rejected: the proof is the cheapest place to kill the thesis (15 T4-h cap
  versus a multi-month life).

## Consequences

Long-run scope is deferred; Phase 4 must produce a verdict - including a
publishable null - before Phase 6 is planned. This is a user-locked decision:
later ADRs do not re-open it.

## Evidence

None yet - decision, not measurement. Phase-4 verdicts will land in RESULTS.md.
