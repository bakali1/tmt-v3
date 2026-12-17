# ADR-0022: D4 - Store read path defaults to prepend-RAG

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D4
- **Gate that locks it:** Phase 1a recall@k + end-to-end; cross-attention only as a Track S arm winning at 58M

## Context

The episodic store needs a read path. Prepend-RAG works unchanged on a pretrained core (Track M) and costs only context tokens; memory cross-attention is more expressive but costs parameters, latency and a warmup that a pretrained core cannot absorb without a memory-wake phase.

## Decision

Canonical default: prepend-RAG, with retrieved slot text prepended to the context - budget k=4 slots × ≤64 tokens = **≤256 tokens of the 512-token window**. Retrieval scoring (dense / BM25 / hybrid RRF) is a Phase 1a arm chosen by recall@k and end-to-end results, gated separately. Memory cross-attention stays a Track S arm: it must beat prepend at 58M on accuracy, latency and context use to survive, and cannot be bolted onto a pretrained core without a budgeted memory-wake warmup.

## Alternatives considered (rejected)

- **Cross-attention as the default read path.** Rejected for now: unproven at 58M, costs ~3.15M params (D5) and a warmup; kept as an arm, not the default.
- **No store (core-only).** Kept only as the baseline arm; F6 says the third store is required.
- **Longer prepend budget.** Rejected: the window is 512 tokens and the core still needs room to generate.

## Consequences

The retrieval arm is decided in Phase 1a on a small tracer, while the read path itself is re-decided at 58M. A retrieval failure is reported by the recall@k ruler, never misread as a mechanism failure.

## Evidence

None yet - Phase 1a has not run.
