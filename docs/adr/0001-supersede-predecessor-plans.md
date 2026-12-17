# ADR-0001: TMT-UNIFIED-PLAN.md supersedes the TMT-2/TMT-3 detailed plans and pasted drafts

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** none (supersede record)
- **Gate that locks it:** none - the unified plan is the canonical planning authority

## Context

Two detailed plans (`TMT-2-DETAILED-PLAN.md`, `TMT-3-DETAILED-PLAN.md`) plus
pasted review/patch drafts coexisted, with different scopes and different
totals. The fork's own history shows where that leads: many parallel plans,
many proxy verdicts, no goal verdict (F12, TMT-UNIFIED-PLAN.md §1.3).
TMT-UNIFIED-PLAN.md (2026-12-17) resolves every disagreement to one option and
records the rejected alternative next to it.

## Decision

`TMT-UNIFIED-PLAN.md` is the single canonical plan for this project. It
supersedes `TMT-2-DETAILED-PLAN.md`, `TMT-3-DETAILED-PLAN.md`, and all pasted
review/patch drafts. This ADR log follows the unified plan only; where an older
document disagrees, the unified plan wins.

Superseded statements stay visible. A past ADR or plan is never silently
edited: a later ADR supersedes it by reference, and the old text remains in
place with its status changed to `superseded by ADR-NNNN`.

## Alternatives considered (rejected)

- **Keep several plans and reconcile per task.** Rejected: reconciliation cost
  was the failure mode, not the fix; it produced conflicting reference numbers.
- **Delete the old plans.** Rejected: the record of what was believed and why
  it changed is evidence; deletion hides it.

## Consequences

Every ADR cites TMT-UNIFIED-PLAN.md sections. Future contradictions are resolved
by writing a new superseding ADR - never by editing history. Old drafts stay on
disk as archaeology, not as authority.

## Evidence

None yet - this is a planning decision, not a measurement.
