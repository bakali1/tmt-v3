# ADR-0006: Goal - does sleep-consolidated learning close more of the gap to joint training?

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §0.5
- **Gate that locks it:** n/a - locked user decision (TMT-UNIFIED-PLAN.md §0); judged by Phase 4

## Context

The project could drift into re-implementing lab practice, or into vague
"general intelligence" claims that a ≤60M model on ~2B tokens cannot support.
The user's goal is narrower and falsifiable: on a single consumer machine, does
verifier-gated, explicitly stored, sleep-consolidated learning close more of the
gap to joint training - and accelerate future acquisition - than standard
sequential fine-tuning?

## Decision

The goal is to discover whether verifier-gated, explicitly stored,
sleep-consolidated learning on a single consumer machine closes more of the gap
to joint training - and accelerates future acquisition - than standard
sequential fine-tuning. It is not a re-implementation of lab practice, and not a
claim of general intelligence.

## Alternatives considered (rejected)

- **Re-implement the published continual-learning stack.** Rejected: no new
  knowledge, and the consumer-hardware constraint is the interesting part.
- **Claim general intelligence or "learning to learn" from retention.**
  Rejected: store acquisition is instant by construction; learning-to-learn is
  judged only on parametric future-domain acquisition (§7.2).
- **Optimize for fluency at this scale.** Rejected: a ≤60M model on ~2B tokens
  cannot support fluency claims; the goal verdict is the gap-to-joint metric.

## Consequences

Every headline comparison reports gap-to-joint and future-domain acquisition,
with RETAIN split core-only / +store / +experts. A null is publishable: if the
full system does not beat replay-LoRA, the thesis is dead and the null is
published (§2 kill condition).

## Evidence

None yet - Phase 4 has not run.
