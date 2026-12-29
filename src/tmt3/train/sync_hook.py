"""Training hook for checkpoint sync: enqueue at promotion, drain off-thread.

The hot path only appends to the on-disk queue (:meth:`SyncHook.enqueue`); a
daemon thread drains it against the remote mirror, so training never blocks
on the network.  ``drain_at_exit`` is the session-end flush: it stops the
thread, runs one final bounded drain and - with ``stop_on_failure`` - raises
:class:`~tmt3.consolidate.sync.SyncFailedError` rather than let an ephemeral
VM disk lose a checkpoint.

Usage::

    from tmt3 import checkpoint_hub as hub
    from tmt3.train import sync_hook

    hook = sync_hook.open_sync_hook("runs/run-42")     # remote from $TMT_HUB_REMOTE
    hook.enqueue(manifest, promoted=True, retain=0.94, no_regression=True)
    ...
    hook.drain_at_exit(budget_s=600)                    # raises on failure
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tmt3 import checkpoint_hub as hub
from tmt3.consolidate import sync

#: Name of the queue file inside a run directory.
QUEUE_FILENAME = "sync_queue.jsonl"


class SyncHook:
    """Promotion-time enqueue + background drain, with a fail-safe exit flush.

    ``stop_on_failure`` (default True) makes :meth:`check` and
    :meth:`drain_at_exit` raise when a checkpoint exhausted its retries -
    the training loop should call ``check()`` at a safe point and stop.
    """

    def __init__(
        self,
        queue: sync.SyncQueue,
        remote: hub.RemoteBackend | None,
        *,
        budget_s: float = 60.0,
        interval_s: float = 30.0,
        hub_dir: str | Path | None = None,
        stop_on_failure: bool = True,
    ) -> None:
        self.queue = queue
        self.remote = remote
        self.hub_dir = hub_dir
        self.stop_on_failure = bool(stop_on_failure)
        self._drainer = sync.SyncDrainer(
            queue, remote, budget_s=budget_s, interval_s=interval_s, hub_dir=hub_dir
        )
        self.last_report: sync.DrainReport | None = None

    def start(self) -> SyncHook:
        """Start the daemon drain thread (idempotent)."""
        self._drainer.start()
        return self

    def enqueue(self, manifest: hub.Manifest, **decision: Any) -> sync.SyncEntry:
        """Record a checkpoint at promotion (never touches the network)."""
        return self.queue.enqueue(manifest, **decision)

    def check(self) -> None:
        """Raise a failed sync at a safe point (no-op when none failed)."""
        if self.stop_on_failure:
            self.queue.raise_if_failed()
        self._drainer.check()

    def drain_at_exit(self, budget_s: float = 600.0) -> sync.DrainReport:
        """Stop the thread and run one final bounded drain.

        With ``stop_on_failure`` a checkpoint that is still FAILED raises
        :class:`~tmt3.consolidate.sync.SyncFailedError` after the report is
        stored in :attr:`last_report` - the queue and the local hub stay
        intact either way.
        """
        joined = self._drainer.stop(timeout=budget_s)
        self._drainer.check()
        if self.stop_on_failure and not joined:
            raise RuntimeError(
                f"checkpoint sync drainer did not stop within {budget_s}s"
            )
        self.last_report = self.queue.drain(
            self.remote, budget_s=budget_s, hub_dir=self.hub_dir
        )
        if self.stop_on_failure and self.last_report.failed:
            self.queue.raise_if_failed()
        if (
            self.stop_on_failure
            and self.remote is not None
            and self.last_report.pending
        ):
            digests = ", ".join(s[:12] for s in self.last_report.pending)
            raise sync.SyncFailedError(
                f"checkpoint sync left pending uploads at exit: {digests}"
            )
        return self.last_report


def open_sync_hook(
    run_dir: str | Path,
    *,
    remote: hub.RemoteBackend | None = None,
    policy: sync.SyncPolicy | None = None,
    budget_s: float = 60.0,
    interval_s: float = 30.0,
    hub_dir: str | Path | None = None,
    stop_on_failure: bool = True,
) -> SyncHook:
    """Build and start the hook for a run directory (queue at ``run_dir``).

    The default policy is :meth:`~tmt3.consolidate.sync.SyncPolicy.pretraining`:
    the pretraining trainer records ``retain=None`` (no CL RETAIN measurement),
    so promoted intermediates are admitted on their NO-REGRESSION verdict
    instead of being held forever.  Pass ``policy=`` to keep the strict ruler
    (e.g. a consolidation flow driving this hook).
    """
    if policy is None:
        policy = sync.SyncPolicy.pretraining()
    queue = sync.SyncQueue(Path(run_dir) / QUEUE_FILENAME, policy=policy)
    if remote is None:
        remote = hub.open_remote()
    return SyncHook(
        queue,
        remote,
        budget_s=budget_s,
        interval_s=interval_s,
        hub_dir=hub_dir,
        stop_on_failure=stop_on_failure,
    ).start()
