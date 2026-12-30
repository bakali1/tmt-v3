"""Checkpoint sync queue: local hub -> remote mirror, fail-safe.

The local content-addressed hub (:mod:`tmt3.checkpoint_hub`) stays the source
of truth; this module decides *what* may leave the machine, persists every
decision in an append-only JSONL queue, and drains it on a daemon thread so
training never blocks on the network.

Policy (:class:`SyncPolicy`)
    A checkpoint is uploadable only when it passed its promotion rulers -
    RETAIN >= ``retain_threshold`` (default 0.90) *and* a measured
    NO-REGRESSION PASS - or when it is the final checkpoint of the run.  ``None``
    (UNMEASURED) is never a pass.  Losers are archived locally (their manifest
    is pinned by ``archive_manifest_hash``) and never uploaded.  The last
    ``keep_last_n`` checkpoints stay *held* as future final candidates;
    anything older that did not pass is archived.

    The one opt-in exception is ``retain_required=False`` (see
    :meth:`SyncPolicy.pretraining`): flows that never measure RETAIN - the
    pretraining trainer records ``retain=None`` - admit a promoted checkpoint
    on its NO-REGRESSION verdict instead.  A *measured* RETAIN is still gated at
    the threshold, and the default policy is unchanged, so consolidation flows
    keep the strict ruler.

Queue (:class:`SyncQueue`)
    Append-only JSONL at ``runs/<run>/sync_queue.jsonl``: every state change
    is one line, replayed last-wins per sha256, so a crash or a torn last line
    never loses a checkpoint.  Content-addressed: re-enqueueing the same bytes
    is a no-op and a partial upload is safely re-uploaded.

Drain (:func:`drain`)
    Upload, then compare the remote's sha256 with the manifest before the
    entry is marked SYNCED (``synced_at``).  Failures back off exponentially up
    to ``max_attempts``; on exhaustion the entry is marked FAILED and the
    drainer reports it - the training loop must stop (fail-safe: an ephemeral
    VM disk must never silently lose a checkpoint).

Usage::

    from tmt3 import checkpoint_hub as hub
    from tmt3.consolidate import sync

    queue = sync.SyncQueue("runs/run-42/sync_queue.jsonl")
    remote = hub.open_remote()                  # None when remote: local
    manifest = hub.push(checkpoint_path)        # local hub is the source of truth
    queue.enqueue(manifest, promoted=True, retain=0.94, no_regression=True)

    drainer = sync.start_background_drain(queue, remote)   # daemon thread
    ...                                        # training is never blocked
    queue.enqueue(final_manifest, final=True)   # session end
    drainer.stop()                             # bounded join
    drainer.check()                            # raises if the mirror failed
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from tmt3 import checkpoint_hub as hub

#: Queue entry states.  Only PENDING entries are ever uploaded.
PENDING = "PENDING"
UPLOADING = "UPLOADING"
SYNCED = "SYNCED"
FAILED = "FAILED"
CORRUPT = "CORRUPT"
HELD = "HELD"
ARCHIVED = "ARCHIVED"

ALL_STATES = (PENDING, UPLOADING, SYNCED, FAILED, CORRUPT, HELD, ARCHIVED)

#: Lower-case status names exposed to reports (the plan's vocabulary).
_STATUS_NAMES = {
    PENDING: "queued",
    UPLOADING: "uploading",
    SYNCED: "synced",
    FAILED: "failed",
    CORRUPT: "corrupt",
    HELD: "held",
    ARCHIVED: "archived",
}


class SyncError(RuntimeError):
    """Base class for sync-queue failures."""


class SyncFailedError(SyncError):
    """A checkpoint exhausted its retries: training must stop, loudly."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncPolicy:
    """Which checkpoints may leave the machine.

    ``retain_threshold`` is the RETAIN ratio a promotion must reach (unified
    plan §7.1 ruler 2) and ``no_regression`` must be a measured PASS -
    UNMEASURED (None) is never a pass.  ``keep_last_n`` is the rolling window
    of recent checkpoints kept as future final candidates (HELD); older
    non-promoted checkpoints are ARCHIVED and never uploaded.  The final
    checkpoint of a run is always uploadable (``upload_final``).

    :meth:`select` answers the per-checkpoint upload question; the rolling
    window needs history, so it is applied by :class:`SyncQueue` when entries
    are rebalanced.

    ``retain_required`` is the opt-in for flows that do not measure RETAIN
    (pretraining): when False, a promoted checkpoint with an unmeasured RETAIN
    is admitted unless NO-REGRESSION measured a FAIL.  It defaults to True, so
    the strict ruler is unchanged everywhere else.
    """

    retain_threshold: float = 0.90
    keep_last_n: int = 1
    upload_final: bool = True
    retain_required: bool = True

    @property
    def retain_min(self) -> float:
        """Backwards-compatible alias for :attr:`retain_threshold`."""
        return self.retain_threshold

    @classmethod
    def pretraining(cls, **overrides: Any) -> SyncPolicy:
        """Policy for pretraining: RETAIN is not measured there, promotions sync.

        The pretrain trainer records ``retain=None`` (the CL RETAIN ruler has
        nothing to score during pretraining) and promotes checkpoints on its
        own schedule.  With ``retain_required=False`` those promoted
        intermediates reach the mirror; a measured regression still vetoes and
        a measured RETAIN is still compared with the threshold.  Other flows
        keep the strict default policy.
        """
        return replace(cls(retain_required=False), **overrides)

    def promoted(self, *, retain: float | None, no_regression: bool | None) -> bool:
        """A promotion ruler verdict: RETAIN >= threshold AND NO-REGRESSION PASS.

        With ``retain_required=False`` an unmeasured RETAIN is admitted on a
        non-failed NO-REGRESSION verdict (``True`` or unmeasured ``None``): the
        trainer's promotion decision is the gate in that flow.  A *measured*
        RETAIN is always compared with ``retain_threshold``, and a measured
        NO-REGRESSION FAIL always rejects.
        """
        if retain is None:
            return not self.retain_required and no_regression is not False
        if no_regression is not True:
            return False
        return float(retain) >= float(self.retain_threshold)

    def select(
        self,
        manifest: hub.Manifest,
        validation_card: Mapping[str, Any] | None = None,
        is_final: bool = False,
    ) -> bool:
        """True iff this checkpoint may be uploaded.

        ``validation_card`` carries the measured rulers (``retain``,
        ``no_regression``); a missing verdict is UNMEASURED, never a pass.
        ``is_final`` marks the last checkpoint of the run, which is always
        kept.  The ``keep_last_n`` window is a queue concern (see the class
        docstring), so it is not decided here.
        """
        if not isinstance(manifest, hub.Manifest):
            raise TypeError(f"expected Manifest, got {type(manifest).__name__}")
        if is_final:
            return bool(self.upload_final)
        card = validation_card or {}
        return self.promoted(
            retain=card.get("retain"), no_regression=card.get("no_regression")
        )

    def admits(self, entry: SyncEntry) -> bool:
        """True iff the entry may be uploaded (the final, or a passing promotion)."""
        if entry.final:
            return bool(self.upload_final)
        return entry.promoted and self.promoted(
            retain=entry.retain, no_regression=entry.no_regression
        )


# ---------------------------------------------------------------------------
# queue entries
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncEntry:
    """One checkpoint's sync record: the manifest plus the queue's decision.

    The JSONL log stores the full record on every transition; replay is
    last-wins per ``manifest.sha256``.
    """

    seq: int
    manifest: dict[str, Any]
    state: str = PENDING
    path: str | None = None
    promoted: bool = False
    retain: float | None = None
    no_regression: bool | None = None
    final: bool = False
    attempts: int = 0
    next_attempt_at: float | None = None
    last_error: str | None = None
    enqueued_at: str = ""
    synced_at: str | None = None

    @property
    def sha256(self) -> str:
        return str(self.manifest["sha256"])

    @property
    def tag(self) -> str:
        return str(self.manifest["tag"])

    @property
    def manifest_tag(self) -> str:
        """The manifest's tag (alias of :attr:`tag`)."""
        return self.tag

    @property
    def status(self) -> str:
        """Lower-case state: queued, uploading, synced, failed, corrupt, held or archived.

        ``uploading`` is only visible while an upload is in flight; a replay
        after a crash maps it back to ``queued`` so the upload is retried.
        """
        return _STATUS_NAMES.get(self.state, self.state.lower())

    def to_manifest(self) -> hub.Manifest:
        return hub.Manifest.from_dict(self.manifest)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SyncEntry:
        manifest = raw["manifest"]
        if not isinstance(manifest, Mapping):
            raise ValueError("entry manifest is not a mapping")
        for key in ("tag", "sha256", "size_bytes"):
            if key not in manifest:
                raise ValueError(f"entry manifest lacks {key!r}")
        return cls(
            seq=int(raw["seq"]),
            manifest=dict(manifest),
            state=str(raw.get("state", PENDING)),
            path=raw.get("path"),
            promoted=bool(raw.get("promoted", False)),
            retain=None if raw.get("retain") is None else float(raw["retain"]),
            no_regression=raw.get("no_regression"),
            final=bool(raw.get("final", False)),
            attempts=int(raw.get("attempts", 0)),
            next_attempt_at=(
                None if raw.get("next_attempt_at") is None else float(raw["next_attempt_at"])
            ),
            last_error=raw.get("last_error"),
            enqueued_at=str(raw.get("enqueued_at", "")),
            synced_at=raw.get("synced_at"),
        )


@dataclass
class DrainReport:
    """Outcome of one bounded drain."""

    synced: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    stopped_budget: bool = False
    elapsed_s: float = 0.0
    latest_error: str | None = None

    @property
    def ok(self) -> bool:
        return not self.failed


# ---------------------------------------------------------------------------
# the persistent queue
# ---------------------------------------------------------------------------


class SyncQueue:
    """Append-only, content-addressed sync queue persisted as JSONL.

    Every transition appends one full record (fsync'd); the in-memory view is
    the last record per sha256.  A torn final line - the only thing a crash
    can produce with an append-only log - is ignored on replay, so the queue
    survives session death and is drained by the next one.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        policy: SyncPolicy | None = None,
        max_attempts: int = 5,
        backoff_base_s: float = 2.0,
        backoff_max_s: float = 300.0,
    ) -> None:
        self.path = Path(path)
        self.policy = policy if policy is not None else SyncPolicy()
        self.max_attempts = int(max_attempts)
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self._lock = threading.RLock()
        self._entries: dict[str, SyncEntry] = {}
        self._reupload_only: set[str] = set()
        self._latest_seq: int | None = None
        self._load()

    # -- persistence --------------------------------------------------

    def _load(self) -> None:
        if not self.path.is_file():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                entry = SyncEntry.from_dict(raw)
            except (ValueError, TypeError, KeyError):
                continue  # torn write or a foreign line: the log is still valid
            # Backoff deadlines are process-local (monotonic clock): a replayed
            # queue retries immediately in the new session instead of waiting
            # out a deadline that means nothing outside the old process.
            if entry.next_attempt_at is not None:
                entry = replace(entry, next_attempt_at=None)
            # An UPLOADING or CORRUPT record means the process died mid-upload:
            # - CORRUPT: crashed before the single allowed re-upload -> PENDING
            #   in _reupload_only (so exactly one re-upload remains).
            # - UPLOADING with the re-upload-in-progress marker (or attempts >= 2
            #   after a corruption mismatch): upload #2 already started/ran ->
            #   fail terminally so a 3rd upload can never happen.
            if entry.state == CORRUPT:
                self._reupload_only.add(entry.sha256)
                entry = replace(entry, state=PENDING)
            elif entry.state == UPLOADING and entry.last_error in (
                "remote bytes mismatch; re-upload in progress",
                "remote bytes do not match the manifest sha256",
            ):
                if entry.last_error == "remote bytes mismatch; re-upload in progress":
                    self._reupload_only.discard(entry.sha256)
                    entry = replace(
                        entry,
                        state=FAILED,
                        last_error=(
                            "HubCorruptionError: remote bytes mismatch persisted "
                            "across re-upload"
                        ),
                    )
                else:
                    self._reupload_only.add(entry.sha256)
                    entry = replace(entry, state=PENDING)
            elif entry.state == UPLOADING:
                entry = replace(entry, state=PENDING)
            elif entry.state in (SYNCED, FAILED):
                self._reupload_only.discard(entry.sha256)
            self._entries[entry.sha256] = entry
        # Reconcile the replayed decisions with the policy this queue is now
        # opened under (a no-op when nothing changes): a checkpoint held by a
        # stricter policy is upgraded once its flow starts admitting it.
        self._rebalance()

    def _append(self, entry: SyncEntry) -> SyncEntry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry.to_dict(), sort_keys=True) + "\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self._entries[entry.sha256] = entry
        return entry

    def _next_seq(self) -> int:
        return max((entry.seq for entry in self._entries.values()), default=0) + 1

    # -- reads --------------------------------------------------------

    def entries(self) -> list[SyncEntry]:
        """Every known entry, oldest first."""
        with self._lock:
            return sorted(self._entries.values(), key=lambda entry: entry.seq)

    def entry(self, sha256: str) -> SyncEntry | None:
        with self._lock:
            return self._entries.get(sha256)

    def pending(self) -> list[SyncEntry]:
        with self._lock:
            return [entry for entry in self.entries() if entry.state == PENDING]

    def failed(self) -> list[SyncEntry]:
        with self._lock:
            return [entry for entry in self.entries() if entry.state == FAILED]

    def held(self) -> list[SyncEntry]:
        with self._lock:
            return [entry for entry in self.entries() if entry.state == HELD]

    def archived(self) -> list[SyncEntry]:
        with self._lock:
            return [entry for entry in self.entries() if entry.state == ARCHIVED]

    def synced(self) -> list[SyncEntry]:
        with self._lock:
            return [entry for entry in self.entries() if entry.state == SYNCED]

    # -- writes -------------------------------------------------------

    def enqueue(
        self,
        manifest: hub.Manifest,
        *,
        path: str | Path | None = None,
        promoted: bool = False,
        retain: float | None = None,
        no_regression: bool | None = None,
        final: bool = False,
    ) -> SyncEntry:
        """Record one checkpoint decision; idempotent per content sha256.

        A SYNCED or FAILED digest is never reopened (re-enqueue returns the
        existing record).  New verdicts upgrade a pending entry in place, so
        the queue can hold a checkpoint until its rulers finish and then be
        told the verdict.  ``final`` marks the last checkpoint of the run.
        """
        if not isinstance(manifest, hub.Manifest):
            raise TypeError(f"expected Manifest, got {type(manifest).__name__}")
        with self._lock:
            existing = self._entries.get(manifest.sha256)
            if existing is not None and existing.state in (SYNCED, FAILED):
                return existing
            entry = SyncEntry(
                seq=existing.seq if existing else self._next_seq(),
                manifest=manifest.to_dict(),
                state=existing.state if existing else (
                    HELD if self.policy.keep_last_n > 0 else ARCHIVED
                ),
                path=(
                    str(path)
                    if path is not None
                    else (existing.path if existing is not None else None)
                ),
                promoted=promoted or (existing.promoted if existing else False),
                retain=(
                    retain
                    if retain is not None
                    else (existing.retain if existing else None)
                ),
                no_regression=(
                    no_regression
                    if no_regression is not None
                    else (existing.no_regression if existing else None)
                ),
                final=final or (existing.final if existing else False),
                attempts=existing.attempts if existing else 0,
                next_attempt_at=existing.next_attempt_at if existing else None,
                last_error=existing.last_error if existing else None,
                enqueued_at=existing.enqueued_at if existing else _now_iso(),
                synced_at=existing.synced_at if existing else None,
            )
            if existing is None and self.policy.admits(entry):
                entry = replace(entry, state=PENDING)
            if existing is not None and entry == existing:
                return existing  # nothing new: the queue stays idempotent
            self._append(entry)
            self._rebalance()
            return self._entries[manifest.sha256]

    def mark_final(self, sha256: str) -> SyncEntry:
        """Declare a digest the final checkpoint of the run: it will be uploaded."""
        with self._lock:
            entry = self._entries.get(sha256)
            if entry is None:
                raise KeyError(f"unknown checkpoint {sha256!r}")
            if entry.state in (SYNCED, FAILED):
                return entry
            self._append(replace(entry, final=True))
            self._rebalance()
            return self._entries[sha256]

    def mark(
        self,
        sha256: str,
        *,
        state: str | None = None,
        attempts: int | None = None,
        last_error: str | None = None,
        synced_at: str | None = None,
        next_attempt_at: float | None = None,
        final: bool | None = None,
    ) -> SyncEntry:
        """Apply an explicit transition to one entry (persisted, append-only).

        This is the low-level escape hatch used by tooling and tests; the drain
        itself goes through :meth:`drain`.  Unknown digests raise ``KeyError``
        and unknown states ``ValueError``.
        """
        with self._lock:
            entry = self._entries.get(sha256)
            if entry is None:
                raise KeyError(f"unknown checkpoint {sha256!r}")
            if state is not None and state not in ALL_STATES:
                raise ValueError(
                    f"unknown state {state!r}; expected one of {ALL_STATES}"
                )
            changes: dict[str, Any] = {}
            for name, value in (
                ("state", state),
                ("attempts", attempts),
                ("last_error", last_error),
                ("synced_at", synced_at),
                ("next_attempt_at", next_attempt_at),
                ("final", final),
            ):
                if value is not None:
                    changes[name] = value
            if attempts is not None:
                changes["attempts"] = int(attempts)
            updated = replace(entry, **changes)
            if updated == entry:
                return entry
            return self._append(updated)

    def _rebalance(self) -> None:
        """Apply the rolling window: recent non-uploadable entries HELD, older ARCHIVED."""
        ordered = self.entries()
        window = max(int(self.policy.keep_last_n), 0)
        recent = {entry.sha256 for entry in ordered[-window:]} if window else set()
        for entry in ordered:
            if entry.state in (SYNCED, FAILED, CORRUPT, UPLOADING):
                continue
            if self.policy.admits(entry):
                wanted = PENDING
            elif entry.sha256 in recent:
                wanted = HELD
            else:
                wanted = ARCHIVED
            if wanted != entry.state:
                self._append(replace(entry, state=wanted))

    def backoff_delay(self, attempts: int) -> float:
        """Exponential backoff after ``attempts`` failures, capped."""
        exponent = max(int(attempts) - 1, 0)
        return min(self.backoff_base_s * (2**exponent), self.backoff_max_s)

    def raise_if_failed(self) -> None:
        """Stop training if any checkpoint exhausted its retries."""
        failed = self.failed()
        if failed:
            digests = ", ".join(entry.sha256[:12] for entry in failed)
            raise SyncFailedError(
                f"checkpoint sync exhausted its retries for {digests}: "
                "the remote mirror is incomplete (the local hub is intact); "
                "training must stop rather than lose checkpoints with the VM disk"
            )

    # -- drain --------------------------------------------------------

    def drain(
        self,
        remote: hub.RemoteBackend | None,
        *,
        budget_s: float | None = None,
        hub_dir: str | Path | None = None,
        clock=time.monotonic,
    ) -> DrainReport:
        """Upload eligible entries, verify each, and persist every outcome.

        Bounded by ``budget_s`` (None = one pass over all due entries).  A
        transient failure never raises: the entry stays PENDING with a backoff
        deadline and the queue on disk is unchanged except for that record.
        An entry that exhausts ``max_attempts`` - or keeps mismatching after
        one re-upload - is marked FAILED on disk and reported; call
        :meth:`raise_if_failed` to stop training.
        """
        started = clock()
        report = DrainReport()
        if remote is None:
            report.pending = [entry.sha256 for entry in self.pending()]
            return report
        while True:
            due = [
                entry
                for entry in self.pending()
                if entry.next_attempt_at is None or entry.next_attempt_at <= clock()
            ]
            if not due:
                break
            for entry in due:
                if budget_s is not None and clock() - started >= budget_s:
                    report.stopped_budget = True
                    break
                state = self._attempt(entry, remote, hub_dir=hub_dir, clock=clock)
                if state == SYNCED and entry.sha256 not in report.synced:
                    report.synced.append(entry.sha256)
                elif state == FAILED and entry.sha256 not in report.failed:
                    report.failed.append(entry.sha256)
            if report.stopped_budget:
                break
            if all(
                self._entries[entry.sha256].state != PENDING
                or (
                    self._entries[entry.sha256].next_attempt_at is not None
                    and self._entries[entry.sha256].next_attempt_at > clock()
                )
                for entry in due
            ):
                break
        report.deferred = [
            entry.sha256
            for entry in self.pending()
            if entry.next_attempt_at is not None and entry.next_attempt_at > clock()
        ]
        report.failed = [entry.sha256 for entry in self.failed()]
        report.pending = [entry.sha256 for entry in self.pending()]
        report.elapsed_s = clock() - started
        report.latest_error = self._update_latest(remote)
        return report

    def _attempt(
        self,
        entry: SyncEntry,
        remote: hub.RemoteBackend,
        *,
        hub_dir: str | Path | None,
        clock,
    ) -> str:
        manifest = entry.to_manifest()
        try:
            source = self._source(entry, hub_dir)
            if entry.sha256 in self._reupload_only:
                self._append(
                    replace(
                        self._entries[entry.sha256],
                        state=UPLOADING,
                        last_error="remote bytes mismatch; re-upload in progress",
                    )
                )
            else:
                self._begin_upload(entry.sha256)
            remote.upload(manifest, source)
            if remote.verify(manifest):
                self._reupload_only.discard(entry.sha256)
                self._append(
                    replace(
                        self._entries[entry.sha256],
                        state=SYNCED,
                        synced_at=_now_iso(),
                        last_error=None,
                        next_attempt_at=None,
                    )
                )
                return SYNCED
            # If we already crashed after persisting CORRUPT, this attempt IS
            # the single allowed re-upload: fail immediately (no 3rd upload).
            if entry.sha256 in self._reupload_only:
                self._reupload_only.discard(entry.sha256)
                raise hub.HubCorruptionError(
                    f"{manifest.tag}: remote bytes still mismatch after one re-upload"
                )
            # Remote hash mismatch: CORRUPT, one re-upload, then stop.
            self._append(
                replace(
                    self._entries[entry.sha256],
                    state=CORRUPT,
                    attempts=entry.attempts + 1,
                    last_error="remote bytes do not match the manifest sha256",
                )
            )
            self._append(
                replace(
                    self._entries[entry.sha256],
                    state=UPLOADING,
                    attempts=entry.attempts + 2,
                    last_error="remote bytes mismatch; re-upload in progress",
                )
            )
            remote.upload(manifest, source)
            if remote.verify(manifest):
                current = self._entries[entry.sha256]
                self._append(
                    replace(
                        current,
                        state=SYNCED,
                        synced_at=_now_iso(),
                        last_error=None,
                        next_attempt_at=None,
                    )
                )
                return SYNCED
            raise hub.HubCorruptionError(
                f"{manifest.tag}: remote bytes still mismatch after one re-upload"
            )
        except Exception as exc:
            return self._record_failure(entry.sha256, exc, clock=clock)

    def _begin_upload(self, sha256: str) -> None:
        """Persist the in-flight state (replayed as PENDING after a crash)."""
        entry = self._entries[sha256]
        if entry.state != UPLOADING:
            self._append(replace(entry, state=UPLOADING))

    def _record_failure(self, sha256: str, exc: BaseException, *, clock) -> str:
        with self._lock:
            entry = self._entries[sha256]
            attempts = entry.attempts + 1
            message = hub.redact(f"{type(exc).__name__}: {exc}")
            terminal = attempts >= self.max_attempts or isinstance(
                exc, hub.HubCorruptionError
            )
            if terminal:
                updated = replace(
                    entry,
                    state=FAILED,
                    attempts=attempts,
                    last_error=message,
                    next_attempt_at=None,
                )
            else:
                updated = replace(
                    entry,
                    state=PENDING,
                    attempts=attempts,
                    last_error=message,
                    next_attempt_at=clock() + self.backoff_delay(attempts),
                )
            self._append(updated)
            return updated.state

    def _source(self, entry: SyncEntry, hub_dir: str | Path | None) -> Path:
        if entry.path is not None and Path(entry.path).is_file():
            return Path(entry.path)
        try:
            blob = hub.blob_path(entry.sha256, hub_dir)
        except hub.HubError as exc:
            raise hub.ManifestNotFoundError(
                f"{entry.tag}: no local source and {exc}"
            ) from None
        if blob.is_file():
            return blob
        raise hub.ManifestNotFoundError(
            f"{entry.tag}: neither the queued path {entry.path!r} nor the local "
            f"hub blob {entry.sha256[:12]} exists"
        )

    def _update_latest(self, remote: hub.RemoteBackend) -> str | None:
        """Point the remote's latest ref at the newest synced checkpoint.

        Best effort: the manifest itself is already mirrored and verified, so
        a ref failure is reported, not raised.  Within one process the ref is
        only re-uploaded when a newer checkpoint was synced (the first drain
        after a restart repairs any stale ref).
        """
        synced = self.synced()
        if not synced:
            return None
        newest = max(synced, key=lambda entry: entry.seq)
        if newest.seq == self._latest_seq:
            return None
        try:
            remote.set_latest(newest.to_manifest())
            self._latest_seq = newest.seq
        except Exception as exc:
            return hub.redact(f"{type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------------------
# one-call drain: the plan's drain(remote, queue, hub, ...) summary
# ---------------------------------------------------------------------------


def drain(
    remote: hub.RemoteBackend | None,
    queue: SyncQueue,
    hub: Any = None,
    *,
    budget_s: float = 600.0,
    max_attempts: int = 5,
    backoff_s: float = 2.0,
    clock=time.monotonic,
) -> dict[str, Any]:
    """Drain ``queue`` against ``remote`` and return a summary dict.

    ``hub`` is the local hub directory (or the :mod:`tmt3.checkpoint_hub`
    module / None for the default ``$TMT_HUB_DIR``); queued entries are
    uploaded from it when no explicit source path exists.  ``max_attempts``
    and ``backoff_s`` configure this drain's retry envelope.

    The summary mirrors :class:`DrainReport` as plain data - ``synced``,
    ``failed``, ``deferred``, ``pending``, ``stopped_budget``, ``elapsed_s``,
    ``latest_error`` and ``ok``.  A non-empty ``failed`` list (``ok`` False)
    is the fail-safe signal: the caller must stop training rather than let an
    ephemeral disk lose a checkpoint.
    """
    hub_dir: str | Path | None
    if hub is None or hasattr(hub, "hub_root"):  # None or the checkpoint_hub module
        hub_dir = None
    elif isinstance(hub, (str, Path)):
        hub_dir = hub
    else:
        raise TypeError(
            "hub must be a path, the checkpoint_hub module or None, "
            f"got {type(hub).__name__}"
        )
    queue.max_attempts = int(max_attempts)
    queue.backoff_base_s = float(backoff_s)
    report = queue.drain(remote, budget_s=budget_s, hub_dir=hub_dir, clock=clock)
    return {
        "synced": list(report.synced),
        "failed": list(report.failed),
        "deferred": list(report.deferred),
        "pending": list(report.pending),
        "stopped_budget": report.stopped_budget,
        "elapsed_s": report.elapsed_s,
        "latest_error": report.latest_error,
        "ok": report.ok,
    }


# ---------------------------------------------------------------------------
# the train hook: background drain, never blocking training
# ---------------------------------------------------------------------------


class SyncDrainer:
    """Daemon-thread drainer: enqueue at promotion, drain off the hot path.

    ``start()`` launches one daemon thread that calls :meth:`SyncQueue.drain`
    every ``interval_s`` (each call bounded by ``budget_s``).  ``stop()`` is a
    bounded join for session end.  ``check()`` re-raises the failure the thread
    hit - a FAILED checkpoint or an unexpected error - so the training loop can
    stop at its next safe point.
    """

    def __init__(
        self,
        queue: SyncQueue,
        remote: hub.RemoteBackend | None,
        *,
        budget_s: float = 60.0,
        interval_s: float = 30.0,
        hub_dir: str | Path | None = None,
    ) -> None:
        self.queue = queue
        self.remote = remote
        self.budget_s = float(budget_s)
        self.interval_s = float(interval_s)
        self.hub_dir = hub_dir
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failure: BaseException | None = None
        self.reports: list[DrainReport] = []

    def start(self) -> SyncDrainer:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="tmt3-sync-drain", daemon=True
        )
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                report = self.queue.drain(
                    self.remote, budget_s=self.budget_s, hub_dir=self.hub_dir
                )
                self.reports.append(report)
                if report.failed:
                    self._failure = SyncFailedError(
                        "checkpoint sync failed for: "
                        + ", ".join(digest[:12] for digest in report.failed)
                    )
                    return
            except BaseException as exc:  # noqa: BLE001 - reported via check()
                self._failure = exc
                return
            self._stop.wait(self.interval_s)

    def stop(self, timeout: float = 30.0) -> bool:
        """Signal the thread and join for at most ``timeout`` seconds."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            return not thread.is_alive()
        return True

    def check(self) -> None:
        """Raise the drainer's failure, if any (call at a safe point)."""
        if self._failure is not None:
            raise self._failure


def start_background_drain(
    queue: SyncQueue,
    remote: hub.RemoteBackend | None,
    *,
    budget_s: float = 60.0,
    interval_s: float = 30.0,
    hub_dir: str | Path | None = None,
) -> SyncDrainer:
    """Create and start a :class:`SyncDrainer` (the one-line train hook)."""
    return SyncDrainer(
        queue, remote, budget_s=budget_s, interval_s=interval_s, hub_dir=hub_dir
    ).start()


# ---------------------------------------------------------------------------
# resume: pull the latest verified manifest without trusting the ref
# ---------------------------------------------------------------------------


def resume_manifest(
    remote: hub.RemoteBackend | None, *, hub_dir: str | Path | None = None
) -> hub.Manifest | None:
    """Pull the latest checkpoint manifest from the remote, verified.

    Never trusts ``refs/latest.json`` blindly: the blob is downloaded
    (re-hashed against the manifest) and ``hub.pull`` cross-checks the pinned
    store fields (``store_hwm``/``tombstone_log_hash``/``archive_manifest_hash``)
    against the checkpoint's own metadata.  Raises
    :class:`~tmt3.checkpoint_hub.HubCorruptionError` or
    :class:`~tmt3.checkpoint_hub.HubStateMismatchError` instead of resuming
    from a manifest that disagrees with its checkpoint.
    """
    if remote is None:
        return None
    manifest = remote.latest()
    if manifest is None:
        return None
    remote.download_blob(manifest.sha256, hub_dir=hub_dir)
    hub.pull(manifest, hub_dir=hub_dir)
    return manifest
