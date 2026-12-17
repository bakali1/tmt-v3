# ADR-0004: Substrate and tokenization decided by controlled test

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §0.3
- **Gate that locks it:** Phase 2 substrate bake-off; read path decided Phase 1a/2

## Context

The plan proposes a hybrid delta+window core, BPE-8k tokenization, and a
prepend-RAG read path, but none of those is allowed to be true by preference.
The upstream/fork flaw (§1.1) is structural: parallel blocks over the same raw
embedding integrate the same input rather than building temporal depth. Which
replacement wins - and whether memory cross-attention earns its extra layers
over plain prepend-RAG - is an empirical question at matched compute.

## Decision

Substrate and tokenization are decided by controlled test at matched
tokens/bytes, judged on bits-per-byte (bpb) plus speed plus recall. The
comparison includes whether memory cross-attention earns its layers over plain
prepend-RAG. Until the tests run, the plan's choices are defaults, not facts.

## Alternatives considered (rejected)

- **Pick the substrate by preference or parameter count.** Rejected: the fork's
  own findings show structure that looks right can be order-losing (F4).
- **Assume cross-attention wins because it is more "memory-like".** Rejected:
  it costs extra parameters and latency; prepend-RAG works on a pretrained core
  unchanged, cross-attention does not (§4.1).
- **Decide tokenization separately from the substrate.** Rejected: byte-level
  and BPE-8k arms interact with sequence length and speed, so they are judged
  together at matched bytes.

## Consequences

Phase 2 arms are pre-registered with a decision rule (best bpb subject to the
MX150 speed floor and parity gate; tie goes to the faster arm). A losing arm is
deleted but its numbers are kept. Nothing in Phase 0 may pre-empt the test.

## Evidence

None yet - Phase 2 has not run.
