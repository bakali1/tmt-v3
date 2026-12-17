# ADR-0013: Probe discipline - fact-level splits, matched nulls, controls, NULL never PASS

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.7
- **Gate that locks it:** binding plan principle - enforced by the CL-ruler gates

## Context

The fork produced capacity "wins" whose readout was at chance (F4), and fitted
probes that reported signal when the split leaked facts. A probe can manufacture
a result faster than a model can earn one.

## Decision

Every fitted probe uses fact-level splits, matched nulls, and nuisance plus copy
controls. No-beat-null is NULL, never PASS. UNMEASURED is not PASS. A CE without
its SE is not a result.

## Alternatives considered (rejected)

- **Refitted probe as the headline metric.** Rejected: ACQUIRE is reported from
  the trained head/adapter only.
- **Random-token splits.** Rejected: they leak facts across train/test.
- **Report only the positive cell.** Rejected: every cell carries the null,
  nuisance control, copy control and coverage figure.

## Consequences

The CL ruler is slower and noisier per run, but a NULL is trustworthy. Thresholds
are fork defaults until pilot variance re-locks them.

## Evidence

`tests/test_cl_ruler.py` (another worker's path) gates the controls; no result
exists yet.
