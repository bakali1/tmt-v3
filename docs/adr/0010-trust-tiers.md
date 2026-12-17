# ADR-0010: Trust tiers for all learning data

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.4
- **Gate that locks it:** binding plan principle - the self-toxic rule is tested in Phase 5, not assumed

## Context

The self-toxic constraint is user-originated: never train on bad data, above
all unverified fresh-model outputs. A chat episode that writes its own model's
words as retrievable user data would launder T0 into T1. The tiers are this
plan's proposal for mechanising the constraint.

## Decision

Every learning datum carries a trust tier:

| Tier | Source | Store (wake) | Parametric (sleep) |
|---|---|---|---|
| T0 | model-generated, unverified | logged/tagged, excluded from the retrieval index | forbidden |
| T1 | user/external, unverified | allowed, tagged with role, retrievable with provenance | only after a recorded check promotes the item to T2 |
| T2 | verified (tests/tools/programmatic truth/human confirm) | allowed | allowed |
| T3 | documented-provenance corpora | n/a | allowed |

Self-generated unverified text is never parametric training data. Role-split
writes at turn boundaries enforce it: user/external text becomes T1 slots;
unverified model replies become T0 log-only. Whether the gated pipeline actually
resists poisoning is tested empirically in Phase 5 (gated vs ungated vs
filtered-dreaming), not assumed.

## Alternatives considered (rejected)

- **Treat all text equally and rely on volume.** Rejected: a weak core's own
  errors are then amplified into weights.
- **Trust the verifier blindly.** Rejected: false-T2 minting via brittle
  verifiers is an explicit Phase-5 test case.
- **Reject all self-generated text without testing.** Rejected: the filtered-
  dreaming comparison is the real competitor and must be measured, with the
  ≤58M scale-limit caveat stated.

## Consequences

Provenance travels with every slot and expert package; promotion is recorded, never
implicit. Known limit, stated honestly: on natural text "verified" mostly reduces
to provenance filtering.

## Evidence

None yet - Phase 5 poison protocol will produce it.
