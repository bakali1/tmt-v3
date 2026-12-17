# ADR-0017: One mainline - experiment branches merge or die weekly

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.11
- **Gate that locks it:** binding plan principle - weekly review

## Context

The fork ended with five branches, one of them stranded (web-ui), and parallel
truths on disk. Parallel branches are where "one system, one set of numbers"
dies.

## Decision

One mainline. Experiment branches merge or are deleted weekly. A branch that
cannot state its verdict in a week is not an experiment, it is clutter.

## Alternatives considered (rejected)

- **Long-lived topic branches.** Rejected: the fork's stranded branches are the
  evidence.
- **Git-flow style release branches.** Rejected: no releases yet, and the
  overhead has no payoff at this scale.

## Consequences

Work in progress is short-lived; results survive as RESULTS.md rows and ADRs,
not as branches. Rebasing cost is accepted weekly rather than deferred forever.

## Evidence

None yet - process principle.
