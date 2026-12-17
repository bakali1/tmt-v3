# ADR-0016: No corpora, weights or secrets in git - ever

- **Date:** 2026-12-17
- **Status:** accepted
- **Plan items:** §3.10
- **Gate that locks it:** binding plan principle - `tools/check_secrets.sh` + `git ls-files` audit in the Phase 0 exit gate

## Context

The fork committed 141,682 Gutenberg lines and had a live secret in a bundle
script (F12). Corpora bloat the repo and blur licence provenance; secrets are
unrecoverable once pushed.

## Decision

No corpora, weights or secrets in git, ever. Data is fetched by script into
gitignored `data/` with a licence/provenance manifest; tokens come from
environment variables or secret files only.

## Alternatives considered (rejected)

- **Commit small corpora "temporarily".** Rejected: temporary commits become
  history; the fork is the proof.
- **Commit weights for convenience.** Rejected: they are large binaries and
  reproducible from config + checkpoint hub.
- **Keep secrets in a script and rotate later.** Rejected: rotation does not
  un-publish history.

## Consequences

Every run is reproducible from fetch scripts + hashes, not from checked-in
artefacts. The tracked-file audit is part of the exit gate, and `data/` must
stay empty in `git ls-files`.

## Evidence

`tools/check_secrets.sh` exists and audits tracked files; it is not a measurement
of model behaviour.
