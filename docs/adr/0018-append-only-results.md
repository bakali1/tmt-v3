# ADR-0018: Append-only results, bounded format

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.12
- **Gate that locks it:** binding plan principle - review of every RESULTS.md change

## Context

The fork's RESULTS.md grew to 5,561 lines of narrative, and past numbers were
edited in place until nobody could tell what was measured when. Numbers belong
in machine-readable artefacts; the log belongs to verdicts.

## Decision

Append-only results in a bounded format: one row per decision in `RESULTS.md`
(date, phase, decision, verdict, evidence), with numeric artefacts as JSON under
`results/` (gitignored). Past rows are never edited or deleted; a correction is
a new row that supersedes the old one.

## Alternatives considered (rejected)

- **Narrative results log.** Rejected: unbounded, unparseable, editable.
- **Numbers inline in the log.** Rejected: they cannot be re-analysed and invite
  silent edits.
- **A wiki or notebook as the record.** Rejected: not in the repo, not diffable,
  not append-only.

## Consequences

Every verdict points at an artefact; a row without evidence is a planning note,
not a result. The log stays short enough to read.

## Evidence

None yet - process principle; `RESULTS.md` currently holds the format header and
an example row only.
