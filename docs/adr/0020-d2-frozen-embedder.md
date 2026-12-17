# ADR-0020: D2 - Frozen standalone embedder (MiniLM-class, 384-d)

- **Date:** 2026-12-17
- **Status:** proposed - default pinned, locks at the gate
- **Plan items:** D2
- **Gate that locks it:** Phase 0 license + `max_seq_length` + MX150 latency check

## Context

The store keys, expert centroids, birth clusters and router embeddings must live
in one address space that never drifts. If the embedder is trainable, core
updates silently stale every historical key and centroid.

## Decision

The canonical default is a standalone MiniLM-class 384-d embedder, frozen before
Phase 1 and never updated. Candidate: `all-MiniLM-L6-v2` (22M, 384-d,
Apache-2.0); the final choice is locked in Phase 0 by license + `max_seq_length`
+ MX150 latency. Inputs are capped at 128 word pieces (the model was trained at
128; its truncation limit is 256), so text is never silently truncated from its
key vector. Every slot and centroid carries `encoder_version_hash` regardless.

## Alternatives considered (rejected)

- **Train the embedder jointly.** Rejected: it drifts the address space and
  invalidates historical keys - the exact failure the freeze prevents.
- **Use the core's token embeddings as store keys.** Rejected: they co-drift
  with the core and are not a stable cross-version space.
- **No embedder (BM25 only).** Rejected: hybrid retrieval keeps dense; BM25 is an
  arm, not the whole index.

## Consequences

One embedder forward per retrieval trigger under the cached-key rule; +88 MB
FP32 weights on MX150 counted in the VRAM budget. Any future embedder change is
a budgeted full re-index.

## Evidence

None yet - the Phase 0 embedder lock (license, `max_seq_length`, latency) is
pending; the MX150 forward latency is recorded as pending with its command.
