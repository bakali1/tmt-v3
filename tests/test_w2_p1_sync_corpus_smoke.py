"""Pure-Python regression tests for Wave-2 P1 fixes (#68-#71 / W2-01..W2-04)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import smoke_phase3_resume_hub as smoke  # noqa: E402
from tmt3.consolidate import sync  # noqa: E402
from tmt3.data import corpus  # noqa: E402
from tmt3.train import sync_hook  # noqa: E402


# ---------------------------------------------------------------------------
# #68 (W2-01): drain_at_exit checks stop(), check(), and pending remote exit
# ---------------------------------------------------------------------------
def test_drain_at_exit_propagates_background_exception():
    class _Drainer:
        def stop(self, timeout=None):
            return True

        def check(self):
            raise RuntimeError("background boom")

    hook = sync_hook.SyncHook(
        queue=SimpleNamespace(),
        remote=None,
        hub_dir=None,
        stop_on_failure=True,
    )
    hook._drainer = _Drainer()
    with pytest.raises(RuntimeError, match="background boom"):
        hook.drain_at_exit(budget_s=1.0)


def test_drain_at_exit_raises_on_failed_join_and_pending_remote():
    class _UnjoinedDrainer:
        def stop(self, timeout=None):
            return False

        def check(self):
            return None

    hook = sync_hook.SyncHook(
        queue=SimpleNamespace(),
        remote=object(),
        hub_dir=None,
        stop_on_failure=True,
    )
    hook._drainer = _UnjoinedDrainer()
    with pytest.raises(RuntimeError, match="did not stop"):
        hook.drain_at_exit(budget_s=0.1)

    class _JoinedDrainer:
        def stop(self, timeout=None):
            return True

        def check(self):
            return None

    class _Queue:
        def drain(self, remote, budget_s, hub_dir):
            return sync.DrainReport(
                pending=["a" * 64],
                stopped_budget=True,
            )

        def raise_if_failed(self):
            raise AssertionError("should not call raise_if_failed with empty failed")

    hook2 = sync_hook.SyncHook(
        queue=_Queue(),
        remote=object(),
        hub_dir=None,
        stop_on_failure=True,
    )
    hook2._drainer = _JoinedDrainer()
    with pytest.raises(sync.SyncFailedError, match="pending uploads"):
        hook2.drain_at_exit(budget_s=0.0)


# ---------------------------------------------------------------------------
# #69 (W2-02): SyncQueue recovers persisted CORRUPT entry on reload
# ---------------------------------------------------------------------------
def test_sync_queue_recovers_corrupt_entry_on_reload(tmp_path: Path):
    q_path = tmp_path / "sync_queue.ndjson"
    sha = "a" * 64
    entry = sync.SyncEntry(
        seq=1,
        manifest={"tag": "t0", "kind": "checkpoint", "step": 1, "sha256": sha, "size_bytes": 10},
        state=sync.CORRUPT,
        path=str(tmp_path / "ckpt.npz"),
        promoted=True,
        attempts=1,
        last_error="remote bytes do not match the manifest sha256",
    )
    q_path.write_text(json.dumps(entry.to_dict()) + "\n", encoding="utf-8")
    reopened = sync.SyncQueue(q_path, policy=sync.SyncPolicy.pretraining())
    pending = reopened.pending()
    assert len(pending) == 1
    assert pending[0].sha256 == sha
    assert pending[0].state == sync.PENDING
    assert pending[0].attempts == 1


def test_corrupt_reopen_allows_only_one_reupload_never_third(tmp_path: Path):
    ckpt = tmp_path / "ckpt.npz"
    payload = b"checkpoint-bytes"
    ckpt.write_bytes(payload)
    import hashlib
    sha = hashlib.sha256(payload).hexdigest()
    q_path = tmp_path / "sync_queue.ndjson"

    class _FailThenSucceedOnThird:
        def __init__(self):
            self.uploads = 0

        def upload(self, manifest, source):
            self.uploads += 1

        def verify(self, manifest):
            # Upload #1 mismatches, upload #2 mismatches, upload #3 would succeed.
            return self.uploads >= 3

    remote = _FailThenSucceedOnThird()
    # Seed queue with persisted CORRUPT state (crash immediately after upload #1
    # mismatched and CORRUPT was fsynced, before the 2nd upload began).
    remote.uploads = 1
    corrupt_entry = sync.SyncEntry(
        seq=1,
        manifest={
            "tag": "t0",
            "kind": "checkpoint",
            "step": 1,
            "sha256": sha,
            "size_bytes": len(payload),
        },
        state=sync.CORRUPT,
        path=str(ckpt),
        promoted=True,
        attempts=1,
        last_error="remote bytes do not match the manifest sha256",
    )
    q_path.write_text(json.dumps(corrupt_entry.to_dict()) + "\n", encoding="utf-8")

    # Reopen and drain: upload #2 mismatches -> MUST fail terminally (NO upload #3!).
    q2 = sync.SyncQueue(q_path, policy=sync.SyncPolicy.pretraining())
    report = q2.drain(remote, budget_s=10.0, hub_dir=None)
    assert remote.uploads == 2
    assert report.synced == []
    assert report.failed == [sha]
    assert q2.entries()[0].state == sync.FAILED


def test_crash_window_5_after_second_upload_mismatch_never_uploads_third(tmp_path: Path):
    import hashlib

    ckpt = tmp_path / "ckpt5.npz"
    payload = b"checkpoint-bytes-5"
    ckpt.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    q_path = tmp_path / "sync_queue_5.ndjson"

    class _Remote:
        def __init__(self):
            self.uploads = 0

        def upload(self, manifest, source):
            self.uploads += 1

        def verify(self, manifest):
            # Upload #1 and #2 mismatch; #3 would succeed if ever called.
            return self.uploads >= 3

    remote = _Remote()
    manifest = sync.hub.Manifest(
        tag="t0", sha256=sha, size_bytes=len(payload)
    )
    q1 = sync.SyncQueue(q_path, policy=sync.SyncPolicy.pretraining())
    q1.enqueue(manifest, path=str(ckpt), promoted=True)

    # Simulate KeyboardInterrupt right after upload #2 mismatches, before _append(FAILED).
    orig_record_failure = q1._record_failure

    def _interrupt_before_failed(s, exc, *, clock):
        raise KeyboardInterrupt("crash before FAILED append")

    q1._record_failure = _interrupt_before_failed
    with pytest.raises(KeyboardInterrupt):
        q1.drain(remote, budget_s=10.0, hub_dir=None)
    assert remote.uploads == 2
    q1._record_failure = orig_record_failure

    # Reopen and drain: MUST transition straight to terminal FAILED with 0 new uploads!
    q2 = sync.SyncQueue(q_path, policy=sync.SyncPolicy.pretraining())
    report = q2.drain(remote, budget_s=10.0, hub_dir=None)
    assert remote.uploads == 2
    assert report.synced == []
    assert q2.entries()[0].state == sync.FAILED


# ---------------------------------------------------------------------------
# #70 (W2-03): corpus._write_sample rejects path traversal & symlink escape
# ---------------------------------------------------------------------------
def test_write_sample_rejects_traversal_and_preserves_victim(tmp_path: Path):
    victim = tmp_path / "victim.txt"
    victim.write_text("do-not-delete", encoding="utf-8")
    out = tmp_path / "sample"
    out.mkdir()
    (out / corpus.MANIFEST_NAME).write_text(
        json.dumps({"files": {"../victim.txt": "0" * 64}}), encoding="utf-8"
    )
    manifest = corpus.SampleManifest(name="test")
    with pytest.raises(ValueError, match="escapes out_dir"):
        corpus._write_sample(out, {}, manifest)
    assert victim.exists() and victim.read_text(encoding="utf-8") == "do-not-delete"


def test_write_sample_rejects_absolute_path_and_symlink(tmp_path: Path):
    victim = tmp_path / "victim2.txt"
    victim.write_text("keep", encoding="utf-8")
    out = tmp_path / "sample2"
    out.mkdir()
    manifest = corpus.SampleManifest(name="test")
    (out / corpus.MANIFEST_NAME).write_text(
        json.dumps({"files": {str(victim): "0" * 64}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="escapes out_dir"):
        corpus._write_sample(out, {}, manifest)
    assert victim.exists()

    link = out / "link.txt"
    link.symlink_to(victim)
    (out / corpus.MANIFEST_NAME).write_text(
        json.dumps({"files": {"link.txt": "0" * 64}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="symlink"):
        corpus._write_sample(out, {}, manifest)
    assert victim.exists()


# ---------------------------------------------------------------------------
# #71 (W2-04): smoke_phase3_resume_hub preserves pre-existing out_dir & KI
# ---------------------------------------------------------------------------
def test_smoke_main_preserves_preexisting_out_dir_on_skip(tmp_path: Path, monkeypatch):
    out = tmp_path / "existing"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    def _skip(_args):
        raise smoke.SmokeSkip("no gpu")

    monkeypatch.setattr(smoke, "run_smoke", _skip)
    rc = smoke.main(["--out-dir", str(out)])
    assert rc == 2
    assert sentinel.exists()


def test_smoke_main_does_not_swallow_keyboard_interrupt(tmp_path: Path, monkeypatch):
    out = tmp_path / "existing_ki"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    def _ki(_args):
        raise KeyboardInterrupt()

    monkeypatch.setattr(smoke, "run_smoke", _ki)
    with pytest.raises(KeyboardInterrupt):
        smoke.main(["--out-dir", str(out)])
    assert sentinel.exists()


def test_smoke_main_preserves_dir_created_concurrently_before_mkdir(tmp_path: Path, monkeypatch):
    out = tmp_path / "race_dir"
    sentinel = out / "concurrent.txt"
    orig_mkdir = Path.mkdir

    def _racy_mkdir(self, mode=0o777, parents=False, exist_ok=False):
        if self == out and not self.exists():
            orig_mkdir(self, mode=mode, parents=parents, exist_ok=False)
            sentinel.write_text("concurrent", encoding="utf-8")
            raise FileExistsError(f"already exists: {self}")
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", _racy_mkdir)
    monkeypatch.setattr(smoke, "run_smoke", lambda _args: (_ for _ in ()).throw(smoke.SmokeSkip("skip")))
    rc = smoke.main(["--out-dir", str(out)])
    assert rc == 2
    assert sentinel.exists()
