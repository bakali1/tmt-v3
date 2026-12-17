# ADR-0011: Parameter roles - decay/gate/memory/router/key-projection are wd-exempt

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.5
- **Gate that locks it:** binding plan principle - enforced by the optimizer API and the config schema test

## Context

F3: weight decay applied to decay logits is the eroder - half-life dropped from 95.4 B to 39.1 B. Multi-timescale memory parameters are structurally different from ordinary weights and must not be regularized like them.

## Decision

Every parameter is tagged with a role: `weight | decay | gate | memory | router`.
Non-`weight` roles are weight-decay exempt with their own LR multiplier, by
default, in every block, enforced by the optimizer API and validated by the
config schema (`param_roles` section).

## Alternatives considered (rejected)

- **One global weight decay and LR.** Rejected: it erodes the memory timescales (F3).
- **Per-block ad-hoc exemptions.** Rejected: they get forgotten; the taxonomy is
  a contract every block must satisfy.
- **Tag only at the optimizer call site.** Rejected: the tag must be part of
  the parameter's construction so it cannot be dropped in a refactor.

## Consequences

Every block declares roles; a new block that forgets a role fails validation.
The optimizer gets one uniform API. The key-projection parameters of
cross-attention are included in the exempt set (the plan's §11 wording lists
them among non-weight roles).

## Evidence

None yet - the config gate is `tests/test_config.py`; decay-vs-no-decay is
re-measured in the substrate bake-off.
