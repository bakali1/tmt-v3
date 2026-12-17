"""Gates for the local content-addressed checkpoint hub (W5).

Each test targets one Phase-0 exit requirement from the unified plan:
a tampered checkpoint is rejected, a mid-run resume reproduces the next step
bit-identically, and a promotion manifest pinning a wrong store high-water
mark is rejected (so a rollback cannot restore weights without store state).
"""

from __future__ import annotations

import copy
from dataclasses import replace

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
