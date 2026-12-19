"""Gates for the local content-addressed checkpoint hub (W5).

Each test targets one Phase-0 exit requirement from the unified plan:
a tampered checkpoint is rejected, a mid-run resume reproduces the next step
bit-identically, and a promotion manifest pinning a wrong store high-water
mark is rejected (so a rollback cannot restore weights without store state).

The second half extends the same gates to the optional remote backend
(``HfRemote``) against an in-memory fake ``huggingface_hub``: the local
backend is unchanged, the mirror is content-addressed, and the token never
appears in a manifest, an error, or a repr.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tmt3 import checkpoint_hub as hub


@pytest.fixture()
def hub_dir(tmp_path, monkeypatch):
    """Point the hub at a scratch directory via its environment variable."""
    root = tmp_path / "hub"
    monkeypatch.setenv(hub.HUB_DIR_ENV, str(root))
    return root


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_checkpoint(
    path,
    *,
    seed=0,
    step=3,
    stream_pos=7,
    store_hwm=5,
    tombstone_log_hash=None,
    archive_manifest_hash=None,
):
    rng = np.random.default_rng(seed)
    params = {"w": rng.standard_normal((4, 3)), "b": rng.standard_normal(3)}
    optimizer = {
        "w.m": np.zeros((4, 3)),
        "w.v": np.zeros((4, 3)),
        "b.m": np.zeros(3),
        "b.v": np.zeros(3),
    }
    return hub.save_checkpoint(
        path,
        params=params,
        optimizer=optimizer,
        rng=np.random.default_rng(seed + 1),
        stream_pos=stream_pos,
        step=step,
        store_hwm=store_hwm,
        tombstone_log_hash=tombstone_log_hash,
        archive_manifest_hash=archive_manifest_hash,
    )


def _flip_byte(path, offset=None):
    data = bytearray(path.read_bytes())
    index = len(data) // 2 if offset is None else offset
    data[index] ^= 0xFF
    path.write_bytes(bytes(data))


def _same_arrays(a: np.ndarray, b: np.ndarray) -> bool:
    """Bit-identical, not merely numerically close."""
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


class TinyTrainer:
    """Fake tiny CPU training state: weights + optimizer dict + RNG + stream pos.

    Deliberately uses the RNG (dropout mask) and the optimizer moments in the
    update, so a resume that restores only weights cannot reproduce the next
    step - which is exactly what the resume gate must distinguish.
    """

    DATA = np.random.default_rng(1234).standard_normal((64, 4))
    TARGET = np.random.default_rng(4321).standard_normal((64, 3))

    def __init__(self, seed=7):
        init = np.random.default_rng(seed)
        self.params = {"w": init.standard_normal((4, 3)), "b": np.zeros(3)}
        self.optimizer = {
            "w.m": np.zeros((4, 3)),
            "w.v": np.zeros((4, 3)),
            "b.m": np.zeros(3),
            "b.v": np.zeros(3),
        }
        self.rng = np.random.default_rng(seed + 1)
        self.stream_pos = 0
        self.step = 0
        self.store_hwm = 0

    def train_step(self):
        x = self.DATA[self.stream_pos]
        y = self.TARGET[self.stream_pos]
        keep = self.rng.random(x.shape) > 0.25  # RNG-dependent dropout
        x = x * keep
        err = x @ self.params["w"] + self.params["b"] - y
        grads = {"w": np.outer(x, err), "b": err}
        for name in ("w", "b"):  # fixed order: bit-reproducible
            m = self.optimizer[f"{name}.m"]
            v = self.optimizer[f"{name}.v"]
            m *= 0.9
            m += 0.1 * grads[name]
            v *= 0.999
            v += 0.001 * grads[name] ** 2
            self.params[name] -= 0.05 * m / (np.sqrt(v) + 1e-8)
        self.stream_pos += 1
        self.step += 1
        self.store_hwm += 1
        return self

    def snapshot(self):
        return {
            "params": {k: v.copy() for k, v in self.params.items()},
            "optimizer": {k: v.copy() for k, v in self.optimizer.items()},
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "stream_pos": self.stream_pos,
            "step": self.step,
        }


def _run(trainer: TinyTrainer, steps: int) -> TinyTrainer:
    for _ in range(steps):
        trainer.train_step()
    return trainer


def _next_step_snapshot(seed=7, warmup=5):
    trainer = _run(TinyTrainer(seed=seed), warmup)
    trainer.train_step()
    return trainer.snapshot()


def _save_trainer(trainer: TinyTrainer, path):
    return hub.save_checkpoint(
        path,
        params=trainer.params,
        optimizer=trainer.optimizer,
        rng=trainer.rng,
        stream_pos=trainer.stream_pos,
        step=trainer.step,
        store_hwm=trainer.store_hwm,
    )


def _load_trainer(path) -> TinyTrainer:
    payload = hub.load_checkpoint(path)
    trainer = TinyTrainer(seed=0)  # shape template; every field is then restored
    trainer.params = {k: v.copy() for k, v in payload.params.items()}
    trainer.optimizer = {k: v.copy() for k, v in payload.optimizer.items()}
    trainer.rng = payload.rng()
    trainer.stream_pos = payload.stream_pos
    trainer.step = payload.step
    trainer.store_hwm = payload.store_hwm
    return trainer


def _assert_same(actual, expected):
    for name, value in expected["params"].items():
        assert _same_arrays(actual["params"][name], value), f"param {name}"
    for name, value in expected["optimizer"].items():
        assert _same_arrays(actual["optimizer"][name], value), f"optimizer {name}"
    assert actual["rng_state"] == expected["rng_state"]
    assert actual["stream_pos"] == expected["stream_pos"]
    assert actual["step"] == expected["step"]


# ---------------------------------------------------------------------------
# transport: content addressing, round-trip, manifests
# ---------------------------------------------------------------------------


def test_push_pull_roundtrip(hub_dir):
    ckpt = _make_checkpoint(hub_dir.parent / "ck.npz")
    manifest = hub.push(ckpt)  # frozen one-argument call

    assert manifest.tag == ckpt.name
    assert manifest.sha256 == hub.sha256_file(ckpt)
    assert manifest.size_bytes == ckpt.stat().st_size
    assert manifest.store_hwm == 5
    assert hub.blob_path(manifest.sha256).is_file()

    pulled = hub.pull(manifest)  # frozen one-argument call
    assert pulled != ckpt
    assert pulled.read_bytes() == ckpt.read_bytes()
    assert hub.verify(ckpt, manifest)
    assert hub.verify(pulled, manifest)
    assert hub.load_manifest(ckpt.name) == manifest


def test_content_addressing_dedupes_identical_bytes(hub_dir, tmp_path):
    a = _make_checkpoint(tmp_path / "a.npz", seed=1)
    b = tmp_path / "b.npz"
    b.write_bytes(a.read_bytes())

    ma = hub.push(a)
    mb = hub.push(b)

    assert ma.sha256 == mb.sha256
    assert ma.tag != mb.tag
    assert list((hub_dir / "blobs").iterdir()) == [hub.blob_path(ma.sha256)]
    assert hub.load_manifest("b.npz") == mb


def test_explicit_hub_dir_overrides_env(tmp_path, monkeypatch):
    monkeypatch.setenv(hub.HUB_DIR_ENV, str(tmp_path / "ignored"))
    ckpt = _make_checkpoint(tmp_path / "ck.npz")

    manifest = hub.push(ckpt, hub_dir=tmp_path / "explicit")

    assert hub.blob_path(manifest.sha256, tmp_path / "explicit").is_file()
    assert not (tmp_path / "ignored").exists()


# ---------------------------------------------------------------------------
# gate: tampered checkpoint rejected (one flipped byte)
# ---------------------------------------------------------------------------


def test_tampered_checkpoint_rejected(hub_dir, tmp_path):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)

    local = tmp_path / "local_copy.npz"
    local.write_bytes(ckpt.read_bytes())
    _flip_byte(local)
    assert not hub.verify(local, manifest)

    blob = hub.blob_path(manifest.sha256)
    _flip_byte(blob)
    assert not hub.verify(blob, manifest)
    with pytest.raises(hub.HubCorruptionError):
        hub.pull(manifest)


def test_push_rejects_unreadable_checkpoint(hub_dir, tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an npz at all")
    with pytest.raises(hub.CheckpointError):
        hub.push(bad)


def test_pull_unknown_manifest_raises(hub_dir, tmp_path):
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    hub.blob_path(manifest.sha256).unlink()
    with pytest.raises(hub.ManifestNotFoundError):
        hub.pull(manifest)


# ---------------------------------------------------------------------------
# gate: resume from a mid-run checkpoint reproduces the next step bit-identically
# ---------------------------------------------------------------------------


def test_resume_mid_run_reproduces_next_step(hub_dir, tmp_path):
    expected = _next_step_snapshot()

    interrupted = _run(TinyTrainer(seed=7), 5)
    manifest = hub.push(_save_trainer(interrupted, tmp_path / "mid_run.npz"))
    restored = _load_trainer(hub.pull(manifest))

    restored.train_step()

    _assert_same(restored.snapshot(), expected)


def test_weights_only_resume_does_not_reproduce(hub_dir, tmp_path):
    """Negative control: without optimizer/RNG/stream position the next step differs."""
    expected = _next_step_snapshot()

    interrupted = _run(TinyTrainer(seed=7), 5)
    manifest = hub.push(_save_trainer(interrupted, tmp_path / "mid_run.npz"))
    payload = hub.load_checkpoint(hub.pull(manifest))

    weights_only = TinyTrainer(seed=0)
    weights_only.params = {k: v.copy() for k, v in payload.params.items()}
    weights_only.train_step()

    assert not _same_arrays(weights_only.params["w"], expected["params"]["w"])


def test_checkpoint_roundtrip_preserves_rng_and_optimizer(hub_dir, tmp_path):
    rng = np.random.default_rng(11)
    params = {"w": np.arange(6.0).reshape(2, 3)}
    optimizer = {"w.m": np.linspace(0, 1, 6).reshape(2, 3)}
    path = hub.save_checkpoint(
        tmp_path / "state.npz",
        params=params,
        optimizer=optimizer,
        rng=rng,
        stream_pos=42,
        step=9,
        store_hwm=3,
    )
    manifest = hub.push(path)

    loaded = hub.load_checkpoint(hub.pull(manifest))

    assert _same_arrays(loaded.params["w"], params["w"])
    assert _same_arrays(loaded.optimizer["w.m"], optimizer["w.m"])
    assert (loaded.stream_pos, loaded.step, loaded.store_hwm) == (42, 9, 3)
    assert loaded.rng_state == rng.bit_generator.state
    assert np.array_equal(loaded.rng().random(8), np.random.default_rng(11).random(8))


# ---------------------------------------------------------------------------
# gate: manifest with a mismatched store high-water mark is rejected
# ---------------------------------------------------------------------------


def test_extra_resume_state_roundtrips(hub_dir, tmp_path):
    """Optional extras (torch RNG bytes, data order, scaler dict) survive push/pull."""
    torch_rng = np.arange(16, dtype=np.uint8)
    path = hub.save_checkpoint(
        tmp_path / "extra.npz",
        params={"w": np.zeros((2, 2))},
        optimizer={"w.m": np.zeros((2, 2))},
        rng=np.random.default_rng(3),
        stream_pos=5,
        step=2,
        extra_state={
            "torch_rng_cpu": torch_rng,
            "data_order": [3, 1, 0],
            "grad_scaler": {"scale": 8.0, "_growth_tracker": 1},
            "best_bpb": 1.5,
        },
    )
    loaded = hub.load_checkpoint(hub.pull(hub.push(path)))

    assert np.array_equal(loaded.extra_state["torch_rng_cpu"], torch_rng)
    assert loaded.extra_state["data_order"] == [3, 1, 0]
    assert loaded.extra_state["grad_scaler"] == {"scale": 8.0, "_growth_tracker": 1}
    assert loaded.extra_state["best_bpb"] == 1.5
    # The core fields are untouched by the extension.
    assert (loaded.step, loaded.stream_pos) == (2, 5)


def test_checkpoint_without_extra_state_still_loads(hub_dir, tmp_path):
    """Backwards compatibility: old checkpoints load with an empty extra_state."""
    loaded = hub.load_checkpoint(_make_checkpoint(tmp_path / "ck.npz"))
    assert loaded.extra_state == {}


def test_extra_resume_state_must_be_serializable(hub_dir, tmp_path):
    with pytest.raises(hub.CheckpointError, match="extra state"):
        hub.save_checkpoint(
            tmp_path / "bad.npz",
            params={"w": np.zeros(1)},
            optimizer={"w.m": np.zeros(1)},
            rng=np.random.default_rng(0),
            stream_pos=0,
            step=0,
            extra_state={"bad": object()},
        )


def test_manifest_with_mismatched_store_hwm_rejected(hub_dir, tmp_path):
    ckpt = _make_checkpoint(tmp_path / "ck.npz", store_hwm=5)
    manifest = hub.push(ckpt)
    assert manifest.store_hwm == 5
    assert hub.verify(ckpt, manifest)

    wrong = replace(manifest, store_hwm=6)
    assert not hub.verify(ckpt, wrong)
    with pytest.raises(hub.HubStateMismatchError):
        hub.pull(wrong)

    # A pin the checkpoint cannot confirm is a mismatch too (UNMEASURED != PASS).
    unpinned = hub.push(_make_checkpoint(tmp_path / "unpinned.npz", store_hwm=None))
    assert unpinned.store_hwm is None
    assert not hub.verify(tmp_path / "unpinned.npz", replace(unpinned, store_hwm=0))
    with pytest.raises(hub.HubStateMismatchError):
        hub.pull(replace(unpinned, store_hwm=0))


@pytest.mark.parametrize("field", ["tombstone_log_hash", "archive_manifest_hash"])
def test_manifest_with_mismatched_store_hashes_rejected(hub_dir, tmp_path, field):
    pinned = {field: "a" * 64}
    ckpt = _make_checkpoint(tmp_path / "ck.npz", **pinned)
    manifest = hub.push(ckpt)
    assert getattr(manifest, field) == "a" * 64

    wrong = replace(manifest, **{field: "b" * 64})
    assert not hub.verify(ckpt, wrong)
    with pytest.raises(hub.HubStateMismatchError):
        hub.pull(wrong)


# ---------------------------------------------------------------------------
# optional remote backend: HfRemote against a fake huggingface_hub
# ---------------------------------------------------------------------------

#: Built at runtime so this file never contains a literal token pattern.
FAKE_TOKEN = "hf_" + "fake" * 10


class _FakeApi:
    """The slice of HfApi the adapter uses: path metadata (LFS sha256)."""

    def __init__(self, hf, token):
        self.hf = hf
        self.token = token

    def get_paths_info(self, repo_id, paths, *, revision=None):
        paths = [paths] if isinstance(paths, str) else paths
        infos = []
        for path in paths:
            if path not in self.hf.files:
                continue
            digest = self.hf.lfs_sha256.get(path)
            lfs = None if digest is None else SimpleNamespace(sha256=digest)
            infos.append(
                SimpleNamespace(path=path, size=len(self.hf.files[path]), lfs=lfs)
            )
        return infos


class FakeHF:
    """In-memory stand-in for the ``huggingface_hub`` module.

    Records every token it is handed so a test can assert the adapter passes
    one, and can fail uploads or corrupt downloads on demand.
    """

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.uploaded: list[str] = []
        self.tokens: list[str | None] = []
        self.fail_uploads = 0
        self.corrupt_downloads: set[str] = set()
        self.lfs_sha256: dict[str, str] = {}
        self.upload_error: str | None = None
        self.download_error: str | None = None

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, token=None, **kwargs):
        self.tokens.append(token)
        if self.upload_error is not None:
            raise RuntimeError(self.upload_error)
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise RuntimeError("503 service unavailable")
        payload = (
            path_or_fileobj
            if isinstance(path_or_fileobj, bytes)
            else Path(path_or_fileobj).read_bytes()
        )
        self.files[path_in_repo] = payload
        self.uploaded.append(path_in_repo)
        return SimpleNamespace(oid=f"oid-{len(self.uploaded)}")

    def hf_hub_download(
        self, repo_id, filename, *, revision=None, local_dir, token=None, **kwargs
    ):
        self.tokens.append(token)
        if self.download_error is not None:
            raise RuntimeError(self.download_error)
        if filename not in self.files:
            raise FileNotFoundError(f"Entry not found: {filename}")
        payload = self.files[filename]
        if filename in self.corrupt_downloads:
            payload = bytes([payload[0] ^ 0xFF]) + payload[1:]
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return str(dest)

    def list_repo_files(self, repo_id, *, revision=None, token=None, **kwargs):
        self.tokens.append(token)
        return sorted(self.files)

    def file_exists(self, repo_id, filename, *, revision=None, token=None, **kwargs):
        self.tokens.append(token)
        return filename in self.files

    def HfApi(self, token=None, **kwargs):  # a method standing in for the class
        return _FakeApi(self, token)


@pytest.fixture()
def fake_hf():
    return FakeHF()


@pytest.fixture()
def hf_remote(hub_dir, fake_hf, monkeypatch):
    """An HfRemote over the fake module, token from the environment."""
    monkeypatch.setenv(hub.HF_TOKEN_ENV, FAKE_TOKEN)
    monkeypatch.delenv(hub.HF_REPO_ENV, raising=False)
    monkeypatch.setattr(hub, "_huggingface_hub", lambda: fake_hf)
    return hub.HfRemote()


def test_remote_switch_defaults_to_local(monkeypatch):
    monkeypatch.delenv(hub.REMOTE_ENV, raising=False)
    assert hub.remote_kind() == "local"
    assert hub.open_remote() is None
    monkeypatch.setenv(hub.REMOTE_ENV, "hf")
    assert hub.remote_kind() == "hf"
    assert isinstance(hub.open_remote(hf=FakeHF()), hub.HfRemote)
    with pytest.raises(hub.HubError):
        hub.remote_kind("s3")


def test_hf_remote_upload_download_roundtrip(hub_dir, hf_remote, fake_hf, tmp_path):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)

    hf_remote.upload(manifest, ckpt)

    assert set(fake_hf.files) == {
        f"blobs/{manifest.sha256}",
        f"manifests/{manifest.sha256}.json",
    }
    assert json.loads(fake_hf.files[f"manifests/{manifest.sha256}.json"]) == (
        manifest.to_dict()
    )
    assert hf_remote.verify(manifest)

    # The mirror can rebuild the local hub on a fresh machine.
    hub.blob_path(manifest.sha256).unlink()
    pulled = hf_remote.download_blob(manifest.sha256)
    assert pulled == hub.blob_path(manifest.sha256)
    assert pulled.read_bytes() == ckpt.read_bytes()
    assert hf_remote.download_manifest(manifest.sha256) == manifest
    assert hf_remote.list_manifests() == [manifest.sha256]
    assert hub.verify(hub.pull(manifest), manifest)


def test_hf_remote_latest_ref(hf_remote, fake_hf, tmp_path):
    assert hf_remote.latest() is None
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    hf_remote.set_latest(manifest)
    assert hf_remote.latest() == manifest


def test_hf_remote_verify_catches_corruption(hub_dir, hf_remote, fake_hf, tmp_path):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    hf_remote.upload(manifest, ckpt)
    assert hf_remote.verify(manifest)

    # Downloaded bytes differ from the manifest -> caught by hashing.
    fake_hf.corrupt_downloads.add(f"blobs/{manifest.sha256}")
    assert not hf_remote.verify(manifest)
    with pytest.raises(hub.HubCorruptionError):
        hf_remote.download_blob(manifest.sha256)

    # Server metadata that lies about the stored bytes is caught too.
    fake_hf.corrupt_downloads.clear()
    fake_hf.lfs_sha256[f"blobs/{manifest.sha256}"] = "0" * 64
    assert not hf_remote.verify(manifest)


def test_hf_remote_upload_rejects_local_corruption(hf_remote, fake_hf, tmp_path):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    _flip_byte(ckpt)
    with pytest.raises(hub.HubCorruptionError):
        hf_remote.upload(manifest, ckpt)
    assert fake_hf.uploaded == []


def test_hf_remote_token_from_env_and_file(hf_remote, fake_hf, hub_dir, tmp_path,
                                          monkeypatch):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    hf_remote.upload(manifest, ckpt)
    assert set(fake_hf.tokens) == {FAKE_TOKEN}
    assert FAKE_TOKEN not in repr(hf_remote)

    # The CLI's token file is the second source.
    monkeypatch.delenv(hub.HF_TOKEN_ENV)
    token_file = tmp_path / "home" / ".cache" / "huggingface" / "token"
    token_file.parent.mkdir(parents=True)
    token_file.write_text(FAKE_TOKEN + "\n")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert hub.hf_token() == FAKE_TOKEN


def test_hf_remote_never_leaks_token(hf_remote, fake_hf, hub_dir, tmp_path):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    fake_hf.upload_error = f"invalid credentials: {FAKE_TOKEN}"

    with pytest.raises(hub.HubError) as caught:
        hf_remote.upload(manifest, ckpt)

    message = str(caught.value)
    assert FAKE_TOKEN not in message
    assert hub._REDACTED in message
    # Nothing the adapter wrote to the remote carries the token either.
    assert all(FAKE_TOKEN not in payload.decode(errors="ignore")
               for payload in fake_hf.files.values())


# ---------------------------------------------------------------------------
# HfRemote: tag-oriented surface (upload revision, tags, verified latest pull)
# ---------------------------------------------------------------------------


def test_hf_remote_upload_returns_a_revision_and_accepts_manifest_json(
    hf_remote, fake_hf, hub_dir, tmp_path
):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    record = tmp_path / "record.json"
    record.write_bytes(hub._manifest_payload(manifest))

    revision = hf_remote.upload(manifest, ckpt, record)

    assert revision == f"oid-{len(fake_hf.uploaded)}"  # the manifest commit
    assert set(fake_hf.files) == {
        f"blobs/{manifest.sha256}",
        f"manifests/{manifest.sha256}.json",
    }
    assert json.loads(fake_hf.files[f"manifests/{manifest.sha256}.json"]) == (
        manifest.to_dict()
    )


def test_hf_remote_upload_rejects_a_mismatched_manifest_json(
    hf_remote, fake_hf, hub_dir, tmp_path
):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    other = hub.push(_make_checkpoint(tmp_path / "other.npz", seed=1))
    record = tmp_path / "record.json"
    record.write_bytes(hub._manifest_payload(other))

    with pytest.raises(hub.HubCorruptionError):
        hf_remote.upload(manifest, ckpt, record)
    assert fake_hf.uploaded == []


def test_hf_remote_remote_sha256_resolves_tags(hf_remote, fake_hf, hub_dir, tmp_path):
    manifest = hub.push(_make_checkpoint(tmp_path / "ck.npz"))
    hf_remote.upload(manifest, hub.blob_path(manifest.sha256))

    assert hf_remote.remote_sha256(manifest.tag) == manifest.sha256
    assert hf_remote.remote_sha256("no-such-tag") is None
    # Path form keeps the low-level meaning (server-side LFS digest).
    assert hf_remote.remote_sha256(f"blobs/{manifest.sha256}") is None
    fake_hf.lfs_sha256[f"blobs/{manifest.sha256}"] = manifest.sha256
    assert hf_remote.remote_sha256(f"blobs/{manifest.sha256}") == manifest.sha256


def test_hf_remote_list_tags(hf_remote, fake_hf, hub_dir, tmp_path):
    assert hf_remote.list_tags() == []
    first = hub.push(_make_checkpoint(tmp_path / "a.npz", seed=1))
    second = hub.push(_make_checkpoint(tmp_path / "b.npz", seed=2))
    hf_remote.upload(first, hub.blob_path(first.sha256))
    hf_remote.upload(second, hub.blob_path(second.sha256))
    assert hf_remote.list_tags() == sorted([first.tag, second.tag])


def test_hf_remote_download_latest_roundtrip(hf_remote, fake_hf, hub_dir, tmp_path):
    assert hf_remote.download_latest(tmp_path / "nothing.npz") is None

    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    hf_remote.upload(manifest, ckpt)
    hf_remote.set_latest(manifest)

    dest = tmp_path / "resumed.npz"
    assert hf_remote.download_latest(dest) == manifest
    assert dest.read_bytes() == ckpt.read_bytes()


def test_hf_remote_download_latest_rejects_corrupted_bytes(
    hf_remote, fake_hf, hub_dir, tmp_path
):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    hf_remote.upload(manifest, ckpt)
    hf_remote.set_latest(manifest)
    fake_hf.corrupt_downloads.add(f"blobs/{manifest.sha256}")

    with pytest.raises(hub.HubCorruptionError):
        hf_remote.download_latest(tmp_path / "bad.npz")


def test_hf_remote_download_latest_rejects_pinned_mismatch(
    hf_remote, fake_hf, hub_dir, tmp_path
):
    ckpt = _make_checkpoint(tmp_path / "ck.npz", store_hwm=5)
    manifest = hub.push(ckpt)
    hf_remote.upload(manifest, ckpt)
    hf_remote.set_latest(replace(manifest, store_hwm=6))

    with pytest.raises(hub.HubCorruptionError):
        hf_remote.download_latest(tmp_path / "bad.npz")


def test_hf_remote_token_resolution_order(tmp_path, monkeypatch, fake_hf):
    home = tmp_path / "home"
    token_file = home / ".cache" / "huggingface" / "token"
    token_file.parent.mkdir(parents=True)
    token_file.write_text("file-token\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(hub.HF_TOKEN_ENV, "env-token")

    # explicit arg > $HF_TOKEN > ~/.cache/huggingface/token
    assert hub.hf_token() == "env-token"
    assert hub.HfRemote(hf=fake_hf)._token == "env-token"
    monkeypatch.delenv(hub.HF_TOKEN_ENV)
    assert hub.hf_token() == "file-token"
    assert hub.HfRemote(hf=fake_hf)._token == "file-token"
    assert hub.HfRemote(token="explicit", hf=fake_hf)._token == "explicit"


def test_hf_remote_missing_token_is_named_and_raised_at_use(
    tmp_path, monkeypatch, fake_hf
):
    monkeypatch.delenv(hub.HF_TOKEN_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))

    remote = hub.HfRemote(hf=fake_hf)  # construction never needs a token
    assert issubclass(hub.HfTokenMissingError, hub.HubError)
    with pytest.raises(hub.HfTokenMissingError):
        remote.list_manifests()


def test_hf_remote_download_errors_are_redacted(hf_remote, fake_hf, hub_dir, tmp_path):
    ckpt = _make_checkpoint(tmp_path / "ck.npz")
    manifest = hub.push(ckpt)
    hf_remote.upload(manifest, ckpt)
    fake_hf.download_error = f"403 forbidden for {FAKE_TOKEN}"

    with pytest.raises(hub.HubError) as caught:
        hf_remote.download_manifest(manifest.sha256)

    message = str(caught.value)
    assert FAKE_TOKEN not in message
    assert hub._REDACTED in message
