# ADR-0028: Checkpoint remote mirror on HuggingFace

- **Date:** 2026-12-17
- **Status:** proposed
- **Gate that locks it:** `tests/test_sync.py` + `tests/test_checkpoint_hub.py` (CPU, fake remote); end-to-end on Colab (S3) is pending

## Context

Colab runs recycle their VM disk without warning. The local content-addressed
checkpoint hub (`checkpoint_hub.py`, ADR-0015) is the source of truth for
resume and rollback, but it dies with the VM. The unified plan's wake/sleep
loop (§6.2 step 6) promotes a checkpoint with a manifest pinning weights,
optimizer/RNG state, stream position and store visibility; that promotion is
the moment a copy must leave the machine. The sync plan
(`tmt3-checkpoint-sync-plan.md`) asks for automatic local-hub to
HuggingFace sync at promotion boundaries, with no manual uploads and no
manual downloads.

Constraints from the unified plan:

- The token travels via env/secret only and never enters git, a manifest, a
  run card, or a checkpoint (§0 ground rules, ADR-0016).
- UNMEASURED != PASS: a checkpoint counts as synced only after hash
  verification.
- The local hub stays authoritative; the remote is an off-machine mirror.
- Training must not block on the network, and a failed backup must stop the
  run loudly instead of silently losing a checkpoint with the disk.

## Decision

**Remote layout.** The HuggingFace repo (`bakali1/tmt3-check-points`,
private, overridable with `TMT_HF_REPO`) mirrors the local hub's content
addressing:

```
manifests/<sha256>.json   the Manifest record (pinned store fields included)
blobs/<sha256>           the checkpoint bytes
refs/latest.json         the newest promoted manifest
```

`HfRemote` in `checkpoint_hub.py` is a thin adapter over `huggingface_hub`
(`upload_file` for the three objects, `hf_hub_download` to fetch). The switch
is `remote: hf | local` (`open_remote`, `TMT_HUB_REMOTE`); `local` is the
default and `push`/`pull`/`verify`/`Manifest` keep their Phase-0 signatures and
behaviour. `huggingface_hub` is imported lazily, so the gate stays
network-free and the package still imports without it.

**Policy and fail-safe.** `consolidate/sync.py` owns the decision:

- Only promoted checkpoints that passed their rulers (RETAIN >= 0.90 and a
  measured NO-REGRESSION PASS) and the final checkpoint of a run may be
  uploaded. UNMEASURED is never a pass. Losers are archived locally, pinned
  by `archive_manifest_hash`, and never uploaded. `keep_last_n` keeps the
  newest checkpoints held as future final candidates.
- The decision log is append-only JSONL (`runs/<run>/sync_queue.jsonl`), one
  full record per transition, replayed last-wins per sha256. A torn last line
  is ignored, so a dead session never loses the queue; the next session
  drains it.
- Uploads are content-addressed and idempotent: identical bytes commit
  nothing, and a partial upload is simply redone.
- After upload the remote's sha256 is compared to the manifest before the
  entry is marked SYNCED (`synced_at`). A mismatch is CORRUPT: one re-upload,
  then FAILED.
- Transient failures back off exponentially up to `max_attempts`. On
  exhaustion the entry is FAILED on disk and the drainer reports it; training
  stops at its next safe point. The queue and the local hub stay intact.
- Draining runs in a daemon thread (`start_background_drain`, bounded
  `drain(budget_s)`, `stop()` with a bounded join), so training never waits on
  the network.
- Resume pulls `refs/latest.json` but never trusts it: the blob is re-hashed
  and the manifest's `store_hwm`/`tombstone_log_hash`/`archive_manifest_hash`
  must match the checkpoint's own pinned metadata before it is used.

**Token handling.** The token comes from `HF_TOKEN` or
`~/.cache/huggingface/token` (`hf auth login`). It is passed to
huggingface_hub only: never stored in a manifest, run card, checkpoint or log
line, and every error string leaving the adapter is redacted. `HfRemote.__repr__`
does not show it. `tools/hf_bootstrap.py` is the one-time, idempotent setup:
it creates the private repo if absent, checks the token, optionally proves
write access with `--probe-write`, and prints the Colab-Secrets instruction -
never the token.

## Alternatives considered (rejected)

- **Keep the HuggingFace transport inside `push`/`pull`.** Rejected: it would
  put the network on the frozen local path and make the gate depend on it.
- **A separate git repo / rsync target.** Rejected: HuggingFace already hosts
  private repos the team uses, with resumable LFS uploads and a Python client;
  no new credentials or infrastructure.
- **Upload every checkpoint.** Rejected: rejected checkpoints are archived
  locally and pinned in the manifest; mirroring them spends bandwidth and
  makes the remote's "latest usable" story ambiguous.
- **Best-effort sync (log and continue).** Rejected: the VM disk is
  ephemeral, so a quiet failure can lose hours of training. The queue stops
  the run instead.
- **Trust `refs/latest.json` on resume.** Rejected: a ref can point at a
  manifest whose pinned store state disagrees with the checkpoint; resume
  re-hashes and cross-checks first.
- **Prune the remote by default.** Rejected: the remote is the backup of last
  resort; retention is an explicit operator decision, not a drain side
  effect.

## Consequences

- A fresh session with a valid token can resume the latest verified
  checkpoint with no human action; a session without one fails fast before
  GPU spend (`hf_bootstrap.py`).
- Every promotion pays one bounded upload; the training loop only pays an
  enqueue.
- The remote cannot be used without a token, and the token's write scope is
  only truly proven by `hf_bootstrap.py --probe-write` (or the first upload).
- The remote grows with every synced checkpoint; pruning stays manual.
- The end-to-end acceptance (kill a session mid-run, resume from a fresh
  one, bit-identical next step) needs a GPU session and is pending.

## Evidence

- `tests/test_checkpoint_hub.py` - local backend unchanged; the HfRemote
  adapter against a fake `huggingface_hub`; token from env/file; token never
  in output, manifests or errors.
- `tests/test_sync.py` - policy selection, idempotent queue, backoff and
  max-attempts, FAILED stops training, verify-before-SYNCED, resume rejects a
  mismatched manifest, queue survives a slow/failing remote.
- `tools/check_secrets.sh` - tracked-file secrets audit.
