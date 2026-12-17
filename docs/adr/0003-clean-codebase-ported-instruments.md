# ADR-0003: Clean codebase from scratch, ported instruments

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §0.2
- **Gate that locks it:** n/a - locked user decision (TMT-UNIFIED-PLAN.md §0)

## Context

The fork carries 141,682 committed Gutenberg corpus lines, a 5,561-line
append-only RESULTS.md, five branches, and engines (numpy/torch) that are not
needed for the new system. At the same time its rulers (`cl_ruler`, `ngram_ce`,
`checkpoint_hub`) carry hard-won correctness work that a rewrite would lose.

## Decision

Build a clean codebase from scratch in the new `tmt3/` repo, but port fork-proven
instruments rather than rewrite them: CE ruler, CL ruler, order-8 n-gram,
retrieval-recall ruler, checkpoint hub, contamination guard. Ports are trimmed
to the new interfaces. Zero committed corpora: data is fetched by script into
gitignored `data/`.

## Alternatives considered (rejected)

- **Continue in the fork repo.** Rejected: committed corpora, append-only
  sprawl and stranded branches are inherited debt, and the fork's engines are
  not the new architecture.
- **Rewrite every instrument from scratch.** Rejected: the rulers are the part
  the fork got right; a rewrite would re-earn the same bugs with no budget for
  it in Phase 0.
- **Port the whole fork.** Rejected: the fork's engine layout is the thing
  being replaced; only instruments and contracts travel.

## Consequences

`tmt3` must re-verify every ported instrument with its own gates, and fork
numbers are not automatically comparable (see ADR-0014 for the n-gram port
deviation). The old repo remains the source material and stays untouched.

## Evidence

None yet - decision, not measurement.
