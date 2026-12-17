# ADR-0024: D6 - Mechanism proof on a pretrained 100-150M core, repeated on the home core

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D6
- **Gate that locks it:** Phase 4M (weeks 5-8)

## Context

The home core is small (~58M) and, early on, weak enough that a mechanism failure and a capability failure look identical. A pretrained 100-150M core isolates the mechanism from the substrate's capacity, while the home core is where the claim must eventually hold.

## Decision

Canonical default: run the compressed-life proof on a pretrained 100-150M core (Track M) first, then repeat it on the own core (Track S, Phase 4S). This is a two-track proof, not a substitution: the Track M result never stands in for the home-core result.

## Alternatives considered (rejected)

- **Home core only.** Rejected: too weak early, produces ambiguous nulls that cannot distinguish mechanism from capacity.
- **Pretrained core only.** Rejected: it would prove somebody else's model, not this system.
- **A larger home core instead.** Rejected: the target is consumer hardware; 100-150M is a proof instrument, not the product.

## Consequences

Two runs of the same life proof, with the pretrained-track domains chosen carefully (synthetic, post-cutoff or niche, with per-domain contamination risk recorded) and the headroom gate applied before any life runs. Prepend-RAG needs no warmup on Track M; a cross-attention Track M choice would need a budgeted memory-wake contingency.

## Evidence

None yet - Phase 4M has not run.
