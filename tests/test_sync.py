"""Gates for the checkpoint sync queue (local hub -> remote mirror).

CPU only, no network: the remote is an in-memory fake implementing the
``RemoteBackend`` protocol.  Each test targets one requirement of the sync
plan: the policy selects only promoted (RETAIN >= 0.90, NO-REGRESSION pass)
and final checkpoints, the queue is idempotent and persistent, retries back
off and then stop training, a checkpoint is only SYNCED after the remote's
hash is verified, resume rejects a mismatched manifest, and a slow or failing
remote never loses the queue.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tmt3 import checkpoint_hub as hub
from tmt3.consolidate import sync
from tmt3.train import sync_hook


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def hub_dir(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    monkeypatch.setenv(hub.HUB_DIR_ENV, str(root))
    return root


@pytest.fixture()
def queue_path(tmp_path):
    return tmp_path / "runs" / "run-42" / "sync_queue.jsonl"


def _make_checkpoint(path, *, seed=0, store_hwm=5, archive_manifest_hash=None):
    rng = np.random.default_rng(seed)
    return hub.save_checkpoint(
        path,
        params={"w": rng.standard_normal((4, 3))},
        optimizer={"w.m": np.zeros((4, 3)), "w.v": np.zeros((4, 3))},
        rng=np.random.default_rng(seed + 1),
        stream_pos=seed,
        step=seed,
        store_hwm=store_hwm,
        archive_manifest_hash=archive_manifest_hash,
    )


def _promote(queue, manifest, *, retain=0.95, no_regression=True, path=None):
    return queue.enqueue(
        manifest,
        path=path,
        promoted=True,
        retain=retain,
        no_regression=no_regression,
    )


class FakeRemote:
    """In-memory ``RemoteBackend``: content-addressed, failure-injectable."""

    repo_id = "fake/tmt3-check-points"

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.uploads: list[str] = []
        self.fail_uploads = 0
        self.corrupt_blobs: set[str] = set()
        self.latest_manifest: hub.Manifest | None = None
        self.latest_errors = 0
        self.upload_delay_s = 0.0

    def _stored(self, sha256):
        payload = self.files.get(f"blobs/{sha256}")
        if payload is not None and sha256 in self.corrupt_blobs:
            payload = bytes([payload[0] ^ 0xFF]) + payload[1:]
        return payload

    def upload(self, manifest, source):
        if self.upload_delay_s:
            time.sleep(self.upload_delay_s)
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise RuntimeError("network down")
        payload = Path(source).read_bytes()
        self.files[f"blobs/{manifest.sha256}"] = payload
        self.files[f"manifests/{manifest.sha256}.json"] = json.dumps(
            manifest.to_dict()
        ).encode()
        self.uploads.append(manifest.sha256)

    def verify(self, manifest):
        payload = self._stored(manifest.sha256)
        if payload is None:
            return False
        return hashlib.sha256(payload).hexdigest() == manifest.sha256

    def download_blob(self, sha256, *, hub_dir=None):
        payload = self._stored(sha256)
        if payload is None:
            raise hub.ManifestNotFoundError(f"remote has no blob {sha256[:12]}")
        if hashlib.sha256(payload).hexdigest() != sha256:
            raise hub.HubCorruptionError(f"remote blob {sha256[:12]} is corrupted")
        dest = hub.blob_path(sha256, hub_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return dest

    def download_manifest(self, sha256):
        return hub.Manifest.from_dict(
            json.loads(self.files[f"manifests/{sha256}.json"])
        )

    def latest(self):
        return self.latest_manifest

    def set_latest(self, manifest):
        if self.latest_errors:
            self.latest_errors -= 1
            raise RuntimeError("ref upload failed")
        self.latest_manifest = manifest


@pytest.fixture()
def remote():
    return FakeRemote()


# ---------------------------------------------------------------------------
# policy: only promoted (RETAIN >= 0.90 and NO-REGRESSION pass) + final
# ---------------------------------------------------------------------------


def test_policy_selects_only_promoted_and_final(queue_path, hub_dir, tmp_path):
    queue = sync.SyncQueue(queue_path, policy=sync.SyncPolicy(keep_last_n=0))
    winner = hub.push(_make_checkpoint(tmp_path / "winner.npz", seed=1))
    low_retain = hub.push(_make_checkpoint(tmp_path / "low.npz", seed=2))
    regressed = hub.push(_make_checkpoint(tmp_path / "regressed.npz", seed=3))
    unmeasured = hub.push(_make_checkpoint(tmp_path / "unmeasured.npz", seed=4))
    final = hub.push(_make_checkpoint(tmp_path / "final.npz", seed=5))

    _promote(queue, winner)
    _promote(queue, low_retain, retain=0.89)
    _promote(queue, regressed, no_regression=False)
    _promote(queue, unmeasured, no_regression=None)
    queue.enqueue(final, final=True, retain=0.10, no_regression=False)

    assert [entry.sha256 for entry in queue.pending()] == [winner.sha256, final.sha256]
    assert {entry.sha256 for entry in queue.archived()} == {
        low_retain.sha256,
        regressed.sha256,
        unmeasured.sha256,
    }


def test_unmeasured_retain_is_never_a_pass(queue_path, hub_dir, tmp_path):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest, retain=None)
    assert queue.pending() == []
    assert not sync.SyncPolicy().promoted(retain=None, no_regression=True)
    assert not sync.SyncPolicy().promoted(retain=0.99, no_regression=None)


def test_pretraining_policy_admits_promoted_intermediates(queue_path, hub_dir, tmp_path):
    """The pretrain flow never measures RETAIN: its promotions are admitted.

    A measured RETAIN is still gated at the threshold and a measured
    NO-REGRESSION FAIL still vetoes - only the unmeasured RETAIN is waived.
    """
    policy = sync.SyncPolicy.pretraining(keep_last_n=0)
    assert policy.retain_required is False
    assert policy.promoted(retain=None, no_regression=True)
    assert policy.promoted(retain=None, no_regression=None)  # first promotion
    assert not policy.promoted(retain=None, no_regression=False)
    assert not policy.promoted(retain=0.50, no_regression=True)  # measured RETAIN gates
    assert not policy.promoted(retain=0.99, no_regression=None)

    queue = sync.SyncQueue(queue_path, policy=policy)
    first = hub.push(_make_checkpoint(tmp_path / "first.npz", seed=1))
    low = hub.push(_make_checkpoint(tmp_path / "low.npz", seed=2))
    regressed = hub.push(_make_checkpoint(tmp_path / "regressed.npz", seed=3))
    _promote(queue, first, retain=None, no_regression=None)
    _promote(queue, low, retain=0.50)
    _promote(queue, regressed, retain=None, no_regression=False)

    assert [entry.sha256 for entry in queue.pending()] == [first.sha256]
    assert {entry.sha256 for entry in queue.archived()} == {low.sha256, regressed.sha256}


def test_reopening_with_the_pretraining_policy_upgrades_held_entries(
    queue_path, hub_dir, tmp_path
):
    """A queue persisted under the strict policy syncs once reopened permissive."""
    strict = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    strict.enqueue(manifest, promoted=True, retain=None, no_regression=True)
    assert strict.entry(manifest.sha256).state == sync.HELD

    reopened = sync.SyncQueue(queue_path, policy=sync.SyncPolicy.pretraining())
    assert reopened.entry(manifest.sha256).state == sync.PENDING


def test_pretraining_policy_uploads_intermediates_and_final(
    queue_path, hub_dir, tmp_path, remote
):
    queue = sync.SyncQueue(queue_path, policy=sync.SyncPolicy.pretraining())
    intermediate = hub.push(_make_checkpoint(tmp_path / "mid.npz", seed=1))
    final = hub.push(_make_checkpoint(tmp_path / "final.npz", seed=2))
    _promote(queue, intermediate, retain=None, no_regression=None)
    queue.enqueue(final, final=True, retain=None, no_regression=None)

    report = queue.drain(remote)

    assert set(report.synced) == {intermediate.sha256, final.sha256}
    assert set(remote.uploads) == {intermediate.sha256, final.sha256}
    assert queue.entry(intermediate.sha256).state == sync.SYNCED


def test_keep_last_n_window_and_final_upgrade(queue_path, hub_dir, tmp_path):
    queue = sync.SyncQueue(queue_path, policy=sync.SyncPolicy(keep_last_n=2))
    manifests = [
        hub.push(_make_checkpoint(tmp_path / f"ck{i}.npz", seed=i)) for i in range(4)
    ]
    for manifest in manifests:
        queue.enqueue(manifest)

    states = {entry.sha256: entry.state for entry in queue.entries()}
    assert states[manifests[0].sha256] == sync.ARCHIVED
    assert states[manifests[1].sha256] == sync.ARCHIVED
    assert states[manifests[2].sha256] == sync.HELD
    assert states[manifests[3].sha256] == sync.HELD

    queue.mark_final(manifests[2].sha256)
    assert queue.entry(manifests[2].sha256).state == sync.PENDING


def test_losers_never_uploaded(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path, policy=sync.SyncPolicy(keep_last_n=1))
    loser = hub.push(_make_checkpoint(tmp_path / "loser.npz"))
    _promote(queue, loser, retain=0.50)
    queue.drain(remote)
    assert remote.uploads == []


# ---------------------------------------------------------------------------
# queue: idempotent, append-only, persistent
# ---------------------------------------------------------------------------


def test_enqueue_is_idempotent(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    lines = len(queue_path.read_text().splitlines())
    _promote(queue, manifest)
    assert len(queue_path.read_text().splitlines()) == lines

    queue.drain(remote)
    assert remote.uploads == [manifest.sha256]
    queue.drain(remote)  # already SYNCED: no second upload
    assert remote.uploads == [manifest.sha256]
    assert queue.entry(manifest.sha256).synced_at is not None
    assert queue.entry(manifest.sha256).state == sync.SYNCED


def test_queue_survives_a_torn_last_line(queue_path, hub_dir, tmp_path):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    with open(queue_path, "a", encoding="utf-8") as fh:
        fh.write('{"seq": 99, "manifest": {"tag": "torn')  # crash mid-append

    replay = sync.SyncQueue(queue_path)
    assert replay.entry(manifest.sha256).state == sync.PENDING


# ---------------------------------------------------------------------------
# retries: exponential backoff, max attempts, FAILED stops training
# ---------------------------------------------------------------------------


def test_backoff_is_exponential_and_capped(queue_path):
    queue = sync.SyncQueue(
        queue_path, backoff_base_s=2.0, backoff_max_s=100.0
    )
    assert [queue.backoff_delay(n) for n in (1, 2, 3, 10)] == [2.0, 4.0, 8.0, 100.0]


def test_transient_failure_backs_off_without_losing_the_entry(
    queue_path, hub_dir, tmp_path, remote
):
    queue = sync.SyncQueue(queue_path, max_attempts=5, backoff_base_s=60.0)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    remote.fail_uploads = 1

    report = queue.drain(remote)

    entry = queue.entry(manifest.sha256)
    assert report.synced == []
    assert entry.state == sync.PENDING
    assert entry.attempts == 1
    assert entry.next_attempt_at is not None
    assert "network down" in entry.last_error
    # Not due yet: a second drain does not retry before the backoff expires.
    queue.drain(remote)
    assert queue.entry(manifest.sha256).attempts == 1


def test_max_attempts_marks_failed_and_stops_training(
    queue_path, hub_dir, tmp_path, remote
):
    queue = sync.SyncQueue(queue_path, max_attempts=3, backoff_base_s=0.0)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    remote.fail_uploads = 99

    report = queue.drain(remote)

    assert report.failed == [manifest.sha256]
    assert not report.ok
    entry = queue.entry(manifest.sha256)
    assert entry.state == sync.FAILED
    assert entry.attempts == 3
    with pytest.raises(sync.SyncFailedError):
        queue.raise_if_failed()
    # The verdict is on disk: the next session sees it too.
    assert sync.SyncQueue(queue_path).entry(manifest.sha256).state == sync.FAILED


# ---------------------------------------------------------------------------
# verify before SYNCED
# ---------------------------------------------------------------------------


def test_corrupted_remote_bytes_are_caught_before_synced(
    queue_path, hub_dir, tmp_path, remote
):
    queue = sync.SyncQueue(queue_path, max_attempts=5)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    remote.corrupt_blobs.add(manifest.sha256)

    report = queue.drain(remote)

    assert report.synced == []
    entry = queue.entry(manifest.sha256)
    assert entry.state == sync.FAILED
    assert "mismatch" in entry.last_error
    assert entry.synced_at is None


def test_synced_only_after_verification(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    report = queue.drain(remote)
    assert report.synced == [manifest.sha256]
    assert queue.entry(manifest.sha256).synced_at is not None
    assert remote.latest_manifest == manifest  # refs/latest.json follows the newest


# ---------------------------------------------------------------------------
# resume: never trust refs/latest.json blindly
# ---------------------------------------------------------------------------


def test_resume_rejects_mismatched_manifest(hub_dir, tmp_path, remote):
    ckpt = _make_checkpoint(tmp_path / "ck.npz", store_hwm=5)
    manifest = hub.push(ckpt)
    remote.upload(manifest, hub.blob_path(manifest.sha256))

    remote.latest_manifest = replace(manifest, store_hwm=6)
    with pytest.raises(hub.HubStateMismatchError):
        sync.resume_manifest(remote)

    remote.latest_manifest = manifest
    assert sync.resume_manifest(remote) == manifest


def test_resume_rejects_corrupted_remote_blob(hub_dir, tmp_path, remote):
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    remote.upload(manifest, hub.blob_path(manifest.sha256))
    remote.latest_manifest = manifest
    remote.corrupt_blobs.add(manifest.sha256)
    with pytest.raises(hub.HubCorruptionError):
        sync.resume_manifest(remote)


def test_resume_without_remote_is_a_noop():
    assert sync.resume_manifest(None) is None


# ---------------------------------------------------------------------------
# slow / failing remote: the queue persists and drains next session
# ---------------------------------------------------------------------------


def test_failing_remote_persists_queue_for_the_next_session(
    queue_path, hub_dir, tmp_path, remote
):
    queue = sync.SyncQueue(queue_path, max_attempts=5, backoff_base_s=60.0)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    remote.fail_uploads = 1

    queue.drain(remote)
    assert queue.entry(manifest.sha256).state == sync.PENDING

    # A fresh session (new process, same disk) replays the queue and succeeds.
    next_session = sync.SyncQueue(queue_path, backoff_base_s=0.0)
    report = next_session.drain(remote)
    assert report.synced == [manifest.sha256]
    assert next_session.entry(manifest.sha256).state == sync.SYNCED


def test_drain_respects_the_budget(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifests = [
        hub.push(_make_checkpoint(tmp_path / f"ck{i}.npz", seed=i)) for i in range(3)
    ]
    for manifest in manifests:
        _promote(queue, manifest)

    report = queue.drain(remote, budget_s=0.0)

    assert report.stopped_budget
    assert remote.uploads == []
    assert len(report.pending) == 3  # everything is still queued


def test_background_drain_uploads_then_stops(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)

    drainer = sync.start_background_drain(
        queue, remote, budget_s=5.0, interval_s=0.01
    )
    try:
        deadline = time.time() + 5
        while remote.uploads != [manifest.sha256] and time.time() < deadline:
            time.sleep(0.01)
    finally:
        assert drainer.stop(timeout=5.0)

    assert remote.uploads == [manifest.sha256]
    drainer.check()  # no failure


def test_drainer_reports_a_failed_sync(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path, max_attempts=1, backoff_base_s=0.0)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    remote.fail_uploads = 99

    drainer = sync.start_background_drain(
        queue, remote, budget_s=5.0, interval_s=0.01
    )
    try:
        deadline = time.time() + 5
        while not queue.failed() and time.time() < deadline:
            time.sleep(0.01)
    finally:
        assert drainer.stop(timeout=5.0)

    with pytest.raises(sync.SyncFailedError):
        drainer.check()


# ---------------------------------------------------------------------------
# tools/hf_bootstrap.py: one-time, idempotent, never prints the token
# ---------------------------------------------------------------------------

#: Built at runtime so this file never contains a literal token pattern.
BOOT_TOKEN = "hf_" + "boot" * 10


def _bootstrap():
    path = Path(__file__).resolve().parents[1] / "tools" / "hf_bootstrap.py"
    spec = importlib.util.spec_from_file_location("hf_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _BootstrapApi:
    def __init__(self, *, exists=False, error=None):
        self.exists = exists
        self.error = error
        self.created: list[str] = []
        self.uploaded: list[str] = []

    def whoami(self):
        if self.error is not None:
            raise RuntimeError(self.error)
        return {"type": "user", "name": "tester"}

    def repo_exists(self, repo_id):
        return self.exists

    def create_repo(self, repo_id, *, private, exist_ok):
        assert private is True and exist_ok is True
        self.created.append(repo_id)
        self.exists = True

    def upload_file(self, **kwargs):
        self.uploaded.append(kwargs["path_in_repo"])

    def create_commit(self, **kwargs):
        self.uploaded.append("deleted:" + kwargs["operations"][0].path_in_repo)


def test_bootstrap_without_a_token_prints_the_instruction(tmp_path, monkeypatch):
    monkeypatch.delenv(hub.HF_TOKEN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    lines: list[str] = []
    assert _bootstrap().main([], print_=lines.append) == 1
    output = "\n".join(lines)
    assert hub.HF_TOKEN_ENV in output
    assert "Colab Secrets" in output


def test_bootstrap_creates_the_private_repo_once(tmp_path, monkeypatch):
    monkeypatch.setenv(hub.HF_TOKEN_ENV, BOOT_TOKEN)
    bootstrap = _bootstrap()
    api = _BootstrapApi()

    assert bootstrap.main([], api=api, print_=lambda line: None) == 0
    assert api.created == [hub.DEFAULT_HF_REPO]

    # Idempotent: the second run sees the repo and creates nothing.
    assert bootstrap.main([], api=api, print_=lambda line: None) == 0
    assert api.created == [hub.DEFAULT_HF_REPO]


def test_bootstrap_redacts_the_token_from_errors(tmp_path, monkeypatch):
    monkeypatch.setenv(hub.HF_TOKEN_ENV, BOOT_TOKEN)
    lines: list[str] = []
    api = _BootstrapApi(error=f"401 for token {BOOT_TOKEN}")
    assert _bootstrap().main([], api=api, print_=lines.append) == 1
    output = "\n".join(lines)
    assert BOOT_TOKEN not in output
    assert hub._REDACTED in output


# ---------------------------------------------------------------------------
# convenience surface: policy.select / entry.status / queue.mark / drain()
# ---------------------------------------------------------------------------


def test_policy_select_matches_the_promotion_rulers(queue_path, hub_dir, tmp_path):
    policy = sync.SyncPolicy()
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))

    assert policy.retain_threshold == 0.90
    assert policy.retain_min == policy.retain_threshold  # backwards-compatible alias
    assert policy.keep_last_n == 1
    assert policy.select(manifest, {"retain": 0.95, "no_regression": True})
    assert not policy.select(manifest, {"retain": 0.89, "no_regression": True})
    assert not policy.select(manifest, {"retain": 0.99, "no_regression": False})
    assert not policy.select(manifest, {"retain": 0.99, "no_regression": None})
    assert not policy.select(manifest, {"retain": None, "no_regression": True})
    assert not policy.select(manifest, None)  # UNMEASURED is never a pass
    assert policy.select(manifest, None, is_final=True)  # the final is always kept
    with pytest.raises(TypeError):
        policy.select({"tag": "not-a-manifest"}, {"retain": 0.99, "no_regression": True})


def test_entry_status_and_manifest_tag(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    entry = _promote(queue, manifest)

    assert entry.manifest_tag == manifest.tag
    assert entry.status == "queued"
    queue.drain(remote)
    assert queue.entry(manifest.sha256).status == "synced"


def test_mark_persists_an_explicit_transition(queue_path, hub_dir, tmp_path):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)

    marked = queue.mark(manifest.sha256, state=sync.HELD, attempts=2, last_error="boom")

    assert (marked.state, marked.attempts, marked.last_error) == (sync.HELD, 2, "boom")
    assert sync.SyncQueue(queue_path).entry(manifest.sha256).attempts == 2
    with pytest.raises(KeyError):
        queue.mark("0" * 64, attempts=1)
    with pytest.raises(ValueError):
        queue.mark(manifest.sha256, state="BOGUS")


def test_module_drain_summary(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifests = [
        hub.push(_make_checkpoint(tmp_path / f"ck{i}.npz", seed=i)) for i in range(2)
    ]
    for manifest in manifests:
        _promote(queue, manifest)

    summary = sync.drain(remote, queue, hub_dir, budget_s=30.0)

    assert summary["ok"] is True
    assert summary["synced"] == [manifest.sha256 for manifest in manifests]
    assert summary["failed"] == []
    assert summary["pending"] == []
    assert summary["stopped_budget"] is False


def test_module_drain_surfaces_failures(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    remote.fail_uploads = 99

    summary = sync.drain(
        remote, queue, hub_dir, budget_s=30.0, max_attempts=2, backoff_s=0.0
    )

    assert summary["ok"] is False
    assert summary["failed"] == [manifest.sha256]
    assert queue.entry(manifest.sha256).state == sync.FAILED


# ---------------------------------------------------------------------------
# train/sync_hook.py: enqueue at promotion, daemon drain, fail-safe exit
# ---------------------------------------------------------------------------


def test_hook_enqueues_at_promotion_and_drains_in_background(
    queue_path, hub_dir, tmp_path, remote
):
    queue = sync.SyncQueue(queue_path)
    hook = sync_hook.SyncHook(queue, remote, budget_s=5.0, interval_s=0.01)
    hook.start()
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    try:
        hook.enqueue(manifest, promoted=True, retain=0.95, no_regression=True)
        deadline = time.time() + 5
        while remote.uploads != [manifest.sha256] and time.time() < deadline:
            time.sleep(0.01)
    finally:
        report = hook.drain_at_exit(budget_s=5.0)

    assert remote.uploads == [manifest.sha256]
    assert report.ok
    hook.check()  # no failure


def test_drain_at_exit_flushes_a_pending_entry(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    hook = sync_hook.SyncHook(queue, remote, budget_s=5.0, interval_s=60.0)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    hook.enqueue(manifest, promoted=True, retain=0.95, no_regression=True)

    report = hook.drain_at_exit(budget_s=5.0)  # not started: still flushes

    assert report.synced == [manifest.sha256]
    assert queue.entry(manifest.sha256).state == sync.SYNCED


def test_hook_stop_on_failure_surfaces(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path, max_attempts=1, backoff_base_s=0.0)
    hook = sync_hook.SyncHook(
        queue, remote, budget_s=5.0, interval_s=0.01, stop_on_failure=True
    )
    hook.start()
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    remote.fail_uploads = 99
    hook.enqueue(manifest, promoted=True, retain=0.95, no_regression=True)
    deadline = time.time() + 5
    while not queue.failed() and time.time() < deadline:
        time.sleep(0.01)

    with pytest.raises(sync.SyncFailedError):
        hook.drain_at_exit(budget_s=5.0)
    with pytest.raises(sync.SyncFailedError):
        hook.check()


def test_hook_without_stop_on_failure_reports_instead(
    queue_path, hub_dir, tmp_path, remote
):
    queue = sync.SyncQueue(queue_path, max_attempts=1, backoff_base_s=0.0)
    hook = sync_hook.SyncHook(
        queue, remote, budget_s=5.0, interval_s=0.01, stop_on_failure=False
    )
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    remote.fail_uploads = 99
    hook.enqueue(manifest, promoted=True, retain=0.95, no_regression=True)

    report = hook.drain_at_exit(budget_s=5.0)

    assert report.failed == [manifest.sha256]
    hook.check()  # stop_on_failure=False: reported, not raised


def test_replayed_uploading_entry_is_retried(queue_path, hub_dir, tmp_path, remote):
    queue = sync.SyncQueue(queue_path)
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    _promote(queue, manifest)
    queue.mark(manifest.sha256, state=sync.UPLOADING)
    assert queue.entry(manifest.sha256).status == "uploading"

    # A crash mid-upload leaves UPLOADING on disk; the next session retries.
    replay = sync.SyncQueue(queue_path)
    assert replay.entry(manifest.sha256).state == sync.PENDING
    assert replay.drain(remote).synced == [manifest.sha256]


def test_bootstrap_check_is_a_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv(hub.HF_TOKEN_ENV, BOOT_TOKEN)
    bootstrap = _bootstrap()
    quiet = lambda line: None  # noqa: E731

    healthy = _BootstrapApi(exists=True)
    assert bootstrap.main(["--check"], api=healthy, print_=quiet) == 0
    assert healthy.created == []

    missing = _BootstrapApi(exists=False)
    assert bootstrap.main(["--check"], api=missing, print_=quiet) == 1
    assert missing.created == []

    assert bootstrap.main(["--check", "--apply"], api=missing, print_=quiet) == 0
    assert missing.created == [hub.DEFAULT_HF_REPO]


def test_bootstrap_check_fails_gracefully(tmp_path, monkeypatch):
    monkeypatch.setenv(hub.HF_TOKEN_ENV, BOOT_TOKEN)
    lines: list[str] = []
    api = _BootstrapApi(error=f"401 for token {BOOT_TOKEN}")

    assert _bootstrap().main(["--check"], api=api, print_=lines.append) == 1

    output = "\n".join(lines)
    assert "check failed" in output
    assert BOOT_TOKEN not in output
    assert hub._REDACTED in output
