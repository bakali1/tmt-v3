"""Gate for the Phase 2 front-end, parameter roles and pretrain trainer (W-C4).

CPU-only, tiny dims, fast. The block modules are owned by parallel workers, so
the trainer runs against fakes implementing their frozen interfaces. The
torch-dependent tests skip cleanly with a reason when torch is absent (offline
CPU build via TMT_TORCH_SITE).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from tmt3 import checkpoint_hub as hub
from tmt3.consolidate import sync
from tmt3.core import frontend, param_roles
from tmt3.train import pretrain

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)

#: Synthetic byte stream: every byte value, repeated.
DATA = bytes(range(64)) * 4


# ---------------------------------------------------------------------------
# front-end
# ---------------------------------------------------------------------------


def test_byte_encode_round_trips():
    for text in ("", "hello", "héllo\n\x00", "🙂 byte-level", "a" * 1000):
        ids = frontend.byte_encode(text)
        assert all(0 <= i < 256 for i in ids)
        assert bytes(ids).decode("utf-8") == text
        assert frontend.byte_decode(ids) == text


def test_vocab_sizes_are_the_frozen_contract():
    assert frontend.VOCAB_SIZES == {"byte": 256, "bpe8k": 8000}


@requires_torch
def test_frontend_ties_embedding_and_head():
    fe = frontend.FrontEnd("byte", d_model=16)
    assert fe.vocab_size() == 256
    # one Parameter, one storage: the tie is real, not a copy
    assert fe.embedding.weight is fe.head.weight
    assert fe.embedding.weight.data_ptr() == fe.head.weight.data_ptr()

    ids = torch.tensor([[65, 66, 67]])
    embedded = fe.embed(ids)
    assert embedded.shape == (1, 3, 16)
    logits = fe.logits(embedded)
    assert logits.shape == (1, 3, 256)

    # a write through the embedding is immediately visible from the head
    with torch.no_grad():
        fe.embedding.weight[65].fill_(1.0)
    assert torch.equal(fe.head.weight[65], fe.embedding.weight[65])
    assert fe.encode("AB") == [65, 66]
    assert fe.decode([65, 66]) == "AB"


@requires_torch
def test_bpe8k_seam_needs_and_uses_a_tokenizer():
    fe = frontend.FrontEnd("bpe8k", d_model=8)
    assert fe.vocab_size() == 8000
    with pytest.raises(RuntimeError, match="tokenizer"):
        fe.encode("hello")
    with pytest.raises(RuntimeError, match="tokenizer"):
        fe.decode([1, 2])

    class Tokenizer:
        def encode(self, text):
            return [ord(char) for char in text]

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    seam = frontend.FrontEnd("bpe8k", d_model=8, tokenizer=Tokenizer())
    assert seam.encode("hi") == [ord("h"), ord("i")]
    assert seam.decode(seam.encode("hi")) == "hi"


@requires_torch
def test_frontend_rejects_unknown_kind():
    with pytest.raises(ValueError, match="kind"):
        frontend.FrontEnd("wordpiece", d_model=8)


# ---------------------------------------------------------------------------
# parameter roles + optimizer groups
# ---------------------------------------------------------------------------


def _tagged_module(roles=param_roles.ROLES):
    class Tagged(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for role in roles:
                param = torch.nn.Parameter(torch.ones(2))
                param.param_role = role
                setattr(self, f"{role}_param", param)

    return Tagged()


@requires_torch
def test_optimizer_roles_are_wd_exempt_and_have_their_own_lr_group():
    tagged = _tagged_module()
    params_by_role = param_roles.tag_parameters(tagged)
    for role in param_roles.ROLES:
        assert len(params_by_role[role]) == 1

    optimizer = param_roles.build_optimizer(params_by_role, lr=1e-3, wd=0.5)
    groups = {group["role"]: group for group in optimizer.param_groups}
    assert set(groups) == set(param_roles.ROLES)
    # weight is the only decayed role
    assert groups["weight"]["weight_decay"] == 0.5
    for role in ("decay", "gate", "memory", "router"):
        assert groups[role]["weight_decay"] == 0.0
        assert groups[role]["params"] == [params_by_role[role][0]]

    scaled = param_roles.build_optimizer(
        params_by_role, lr=1e-3, wd=0.5, role_lr_mult={"decay": 0.1, "router": 2.0}
    )
    scaled_groups = {group["role"]: group for group in scaled.param_groups}
    assert scaled_groups["decay"]["lr"] == pytest.approx(1e-4)
    assert scaled_groups["router"]["lr"] == pytest.approx(2e-3)
    assert scaled_groups["weight"]["lr"] == pytest.approx(1e-3)
    assert scaled_groups["gate"]["lr"] == pytest.approx(1e-3)  # default multiplier 1


@requires_torch
def test_untagged_parameter_raises():
    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tagged = torch.nn.Parameter(torch.ones(2))
            self.tagged.param_role = "weight"
            self.forgotten = torch.nn.Parameter(torch.ones(2))

    with pytest.raises(ValueError, match="untagged"):
        param_roles.tag_parameters(Mixed())


@requires_torch
def test_module_role_is_inherited_and_tied_params_reported_once():
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.memory = torch.nn.Linear(4, 4)
            self.memory.param_role = "memory"
            self.tied_a = torch.nn.Linear(4, 4, bias=False)
            self.tied_b = torch.nn.Linear(4, 4, bias=False)
            self.tied_a.param_role = "router"
            self.tied_b.param_role = "router"
            self.tied_b.weight = self.tied_a.weight  # one Parameter reachable twice

    tagged = param_roles.tag_parameters(Tied())
    assert len(tagged["memory"]) == 2  # weight + bias inherit the module role
    assert len(tagged["router"]) == 1  # tied: reported once


@requires_torch
def test_role_conflicts_and_unknown_roles_raise():
    class Conflict:
        def __init__(self):
            self.param = torch.nn.Parameter(torch.ones(1))

        def parameters(self):
            return {"weight": [self.param], "decay": [self.param]}

    with pytest.raises(ValueError, match="shared across roles"):
        param_roles.tag_parameters(Conflict())

    class BadRole(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.param = torch.nn.Parameter(torch.ones(1))
            self.param.param_role = "momentum"

    with pytest.raises(ValueError, match="unknown parameter role"):
        param_roles.tag_parameters(BadRole())


@requires_torch
def test_build_optimizer_rejects_unknown_and_empty_roles():
    with pytest.raises(ValueError, match="unknown parameter role"):
        param_roles.build_optimizer({"decays": [torch.nn.Parameter(torch.ones(1))]})
    with pytest.raises(ValueError, match="no parameters"):
        param_roles.build_optimizer({})


# ---------------------------------------------------------------------------
# trainer: fakes for the blocks owned by the parallel workers
# ---------------------------------------------------------------------------


class FakeBlock:
    """Frozen block interface fake: role-tagged parameters, (out, state) returns."""

    def __init__(self, kind, d_model):
        self.kind = kind
        self.proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.scale = torch.nn.Parameter(torch.zeros(d_model))
        self.calls = 0

    def parameters(self):
        return {"weight": [self.proj.weight], "decay": [self.scale]}

    def chunkwise(self, x, state=None):
        self.calls += 1
        return self.proj(x), None

    def forward(self, x, state=None):
        self.calls += 1
        return self.proj(x), None

    def recurrent(self, x, state=None):
        return self.forward(x, state)


@pytest.fixture()
def fakes(monkeypatch):
    def make_delta(**kwargs):
        return FakeBlock("delta", kwargs.get("d_model", 640))

    def make_window(**kwargs):
        return FakeBlock("window", kwargs.get("d_model", 640))

    def make_tmt0(**kwargs):
        return FakeBlock("tmt0", kwargs.get("d_model", 640))

    monkeypatch.setattr(pretrain, "DeltaBlock", make_delta)
    monkeypatch.setattr(pretrain, "WindowAttention", make_window)
    monkeypatch.setattr(pretrain, "TMT0Block", make_tmt0)


@pytest.fixture()
def hub_dir(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    monkeypatch.setenv(hub.HUB_DIR_ENV, str(root))
    return root


def tiny_cfg(tmp_path, **overrides):
    values = dict(
        arm="hybrid",
        d_model=16,
        n_layers=4,
        d_ff=24,
        window=8,
        chunk=4,
        seq_len=8,
        batch_size=2,
        lr=1e-2,
        steps=3,
        seed=0,
        precision="fp32",
        out_dir=str(tmp_path / "run"),
        extras={"n_heads": 2, "promote_every": 2},
    )
    values.update(overrides)
    return pretrain.PretrainConfig(**values)


def test_layer_patterns_match_the_arms():
    assert pretrain._layer_kinds("window", 12) == ["window"] * 12
    assert pretrain._layer_kinds("tmt0", 12) == ["tmt0"] * 12
    hybrid = pretrain._layer_kinds("hybrid", 12)
    assert hybrid == ["delta", "delta", "delta", "window"] * 3
    assert hybrid.count("delta") == 9 and hybrid.count("window") == 3
    assert pretrain._layer_kinds("hybrid", 4) == ["delta", "delta", "delta", "window"]
    with pytest.raises(ValueError, match="unknown arm"):
        pretrain._layer_kinds("mamba", 4)


@requires_torch
def test_three_step_smoke_train_writes_checkpoint_and_manifest(
    tmp_path, hub_dir, fakes
):
    cfg = tiny_cfg(tmp_path)
    metrics = pretrain.train_arm(cfg, DATA)

    assert metrics["arm"] == "hybrid"
    assert metrics["steps"] == 3
    assert len(metrics["loss_tail"]) == 3
    assert all(math.isfinite(loss) for loss in metrics["loss_tail"])
    assert metrics["tok_per_s"] > 0
    # byte vocab: bpb is exactly the eval CE in bits
    assert metrics["bpb"] == pytest.approx(metrics["val_loss"] / math.log(2))
    assert metrics["bpb_se"] >= 0
    # fake blocks declare a decay role: it survives into the optimizer report
    assert set(metrics["parameter_roles"]) == {"weight", "decay"}

    # promotions at step 2 and at session end, each a manifest in the hub
    assert metrics["checkpoints"] == ["hybrid-step000002", "hybrid-final-step000003"]
    for tag in metrics["checkpoints"]:
        manifest = hub.load_manifest(tag)
        assert manifest.tag == tag
        assert hub.verify(hub.pull(manifest), manifest)

    final = hub.load_checkpoint(hub.pull(hub.load_manifest(metrics["checkpoints"][-1])))
    assert final.step == 3
    assert final.stream_pos == metrics["tokens"]
    assert final.params  # weights
    assert final.optimizer  # resumability: optimizer state is in the checkpoint
    assert any(name.endswith(".exp_avg") for name in final.optimizer)

    saved = json.loads((tmp_path / "run" / "metrics_hybrid.json").read_text())
    assert saved["bpb"] == metrics["bpb"]


@requires_torch
def test_healthy_run_records_every_optimizer_step(tmp_path, hub_dir, fakes):
    """The loop reports real optimizer steps: no silent AMP-style skip."""
    metrics = pretrain.train_arm(tiny_cfg(tmp_path), DATA)
    assert metrics["steps"] == 3
    assert metrics["optimizer_steps"] == 3
    assert metrics["skipped_steps"] == 0


@requires_torch
def test_skipped_optimizer_steps_refuse_a_non_resumable_checkpoint(
    tmp_path, hub_dir, fakes, monkeypatch
):
    """Every step skipped (AMP overflow) => a clear error, not an empty-state save."""
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, *a, **k: None)
    with pytest.raises(RuntimeError, match="optimizer has no state"):
        pretrain.train_arm(tiny_cfg(tmp_path), DATA)
    checkpoints = tmp_path / "run" / "checkpoints"
    assert not checkpoints.exists() or not list(checkpoints.glob("*.npz"))


@requires_torch
def test_one_skipped_step_still_checkpoints(tmp_path, hub_dir, fakes, monkeypatch):
    """An isolated no-op step is fine: later steps give the optimizer state."""
    original = torch.optim.AdamW.step
    calls = {"n": 0}

    def skip_first(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", skip_first)
    metrics = pretrain.train_arm(tiny_cfg(tmp_path), DATA)
    assert metrics["checkpoints"] == ["hybrid-step000002", "hybrid-final-step000003"]
    final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(metrics["checkpoints"][-1]))
    )
    assert final.optimizer  # resumable despite the first no-op step



    out = tmp_path / "shared"
    window = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", out_dir=str(out)), DATA
    )
    hybrid = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="hybrid", out_dir=str(out)), DATA
    )

    window_saved = json.loads((out / "metrics_window.json").read_text())
    hybrid_saved = json.loads((out / "metrics_hybrid.json").read_text())
    assert window_saved["arm"] == "window"
    assert hybrid_saved["arm"] == "hybrid"
    assert window_saved["bpb"] == window["bpb"]
    assert hybrid_saved["bpb"] == hybrid["bpb"]
    # the old shared filename is not used, so neither arm clobbers the other
    assert not (out / "metrics.json").exists()


@requires_torch
def test_sync_hook_enqueues_at_promotion_and_drains_at_exit(
    tmp_path, hub_dir, fakes
):
    class FakeSyncHook:
        def __init__(self):
            self.enqueued = []
            self.drains = 0

        def enqueue(self, manifest, **decision):
            self.enqueued.append((manifest, decision))

        def drain_at_exit(self, *args, **kwargs):
            self.drains += 1

    hook = FakeSyncHook()
    cfg = tiny_cfg(tmp_path, sync=True)
    metrics = pretrain.train_arm(cfg, DATA, sync_hook=hook)

    assert len(hook.enqueued) == len(metrics["checkpoints"]) == 2
    final_manifest, final_decision = hook.enqueued[-1]
    assert final_manifest.tag == "hybrid-final-step000003"
    assert final_decision["final"] is True
    assert final_decision["retain"] is None  # UNMEASURED is never a pass
    assert hook.drains == 1


@requires_torch
def test_failed_drain_raises_and_stops_the_run(tmp_path, hub_dir, fakes):
    class FailingSyncHook:
        def __init__(self):
            self.enqueued = []
            self.drains = 0

        def enqueue(self, manifest, **decision):
            self.enqueued.append((manifest, decision))

        def drain_at_exit(self, *args, **kwargs):
            self.drains += 1
            raise sync.SyncFailedError("simulated failed drain")

    hook = FailingSyncHook()
    cfg = tiny_cfg(tmp_path, sync=True)
    with pytest.raises(sync.SyncFailedError):
        pretrain.train_arm(cfg, DATA, sync_hook=hook)
    assert hook.enqueued  # the promotion happened before the failure
    assert hook.drains == 1


@requires_torch
def test_same_seed_gives_identical_loss(tmp_path, hub_dir, fakes):
    first = pretrain.train_arm(tiny_cfg(tmp_path, out_dir=str(tmp_path / "a")), DATA)
    second = pretrain.train_arm(tiny_cfg(tmp_path, out_dir=str(tmp_path / "b")), DATA)
    assert first["loss_tail"] == second["loss_tail"]
    assert first["bpb"] == second["bpb"]
    assert first["checkpoints"] == second["checkpoints"]

    other = pretrain.train_arm(
        tiny_cfg(tmp_path, seed=1, out_dir=str(tmp_path / "c")), DATA
    )
    assert other["loss_tail"] != first["loss_tail"]


class RecordingRemote:
    """Minimal in-memory RemoteBackend: records every uploaded sha256."""

    repo_id = "fake/tmt3-check-points"

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.uploads: list[str] = []
        self.latest = None

    def upload(self, manifest, source):
        payload = Path(source).read_bytes()
        self.files[f"blobs/{manifest.sha256}"] = payload
        self.files[f"manifests/{manifest.sha256}.json"] = json.dumps(
            manifest.to_dict()
        ).encode()
        self.uploads.append(manifest.sha256)

    def verify(self, manifest):
        payload = self.files.get(f"blobs/{manifest.sha256}")
        return payload is not None and hashlib.sha256(payload).hexdigest() == manifest.sha256

    def set_latest(self, manifest):
        self.latest = manifest


@requires_torch
def test_promoted_intermediate_checkpoints_reach_the_remote(
    tmp_path, hub_dir, fakes, monkeypatch
):
    """A promoted intermediate (retain=None) is uploaded, not only the final."""
    remote = RecordingRemote()
    monkeypatch.setattr(hub, "open_remote", lambda *args, **kwargs: remote)

    metrics = pretrain.train_arm(tiny_cfg(tmp_path, sync=True), DATA)

    assert metrics["checkpoints"] == ["hybrid-step000002", "hybrid-final-step000003"]
    expected = {hub.load_manifest(tag).sha256 for tag in metrics["checkpoints"]}
    assert expected <= set(remote.uploads)
    assert remote.latest is not None
    assert remote.latest.sha256 == hub.load_manifest(metrics["checkpoints"][-1]).sha256


@requires_torch
def test_resume_split_run_reproduces_the_unbroken_run(tmp_path, hub_dir, fakes):
    """Save at the step-2 promotion, resume to step 4: bit-identical continuation."""
    full = pretrain.train_arm(
        tiny_cfg(tmp_path, steps=4, out_dir=str(tmp_path / "full")), DATA
    )
    mid_path = hub.pull(hub.load_manifest(full["checkpoints"][0]))

    resumed = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            steps=4,
            out_dir=str(tmp_path / "resumed"),
            resume_from=str(mid_path),
        ),
        DATA,
    )

    assert resumed["resume_step"] == 2
    assert resumed["resumed_from"] == str(mid_path)
    assert resumed["resume_notes"] == []
    # exact, not approximately: weights, optimizer moments/step, bpb and data position
    assert resumed["bpb"] == full["bpb"]
    assert resumed["val_loss"] == full["val_loss"]
    full_final = hub.load_checkpoint(hub.pull(hub.load_manifest(full["checkpoints"][-1])))
    resumed_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(resumed["checkpoints"][-1]))
    )
    assert resumed_final.step == full_final.step == 4
    assert resumed_final.stream_pos == full_final.stream_pos
    assert set(resumed_final.params) == set(full_final.params)
    for name in full_final.params:
        assert np.array_equal(resumed_final.params[name], full_final.params[name]), name
    assert set(resumed_final.optimizer) == set(full_final.optimizer)
    for name in full_final.optimizer:
        assert np.array_equal(
            resumed_final.optimizer[name], full_final.optimizer[name]
        ), name


@requires_torch
def test_restore_resume_checkpoint_places_step_on_param_device_when_fused(monkeypatch):
    """Fused AdamW keeps state['step'] on param.device; non-fused uses CPU."""
    model = torch.nn.Linear(2, 2, bias=False)
    rng = np.random.default_rng(0)
    payload = hub.Checkpoint(
        params={"weight": np.ones((2, 2), dtype=np.float32)},
        optimizer={
            "weight.step": np.array(5.0, dtype=np.float32),
            "weight.exp_avg": np.zeros((2, 2), dtype=np.float32),
            "weight.exp_avg_sq": np.zeros((2, 2), dtype=np.float32),
        },
        rng_state=rng.bit_generator.state,
        stream_pos=16,
        step=5,
        extra_state={},
    )
    seen_devices: list = []
    real_tensor = torch.tensor

    def spy_tensor(val, *args, device=None, **kwargs):
        seen_devices.append(device)
        return real_tensor(val, *args, device="cpu", **kwargs)

    monkeypatch.setattr(torch, "tensor", spy_tensor)

    # Non-fused -> CPU
    opt_plain = torch.optim.AdamW([{"params": list(model.parameters()), "fused": False}])
    pretrain._restore_resume_checkpoint(
        payload, model=model, optimizer=opt_plain, scaler=None, rng=rng, order=[]
    )
    assert seen_devices == [torch.device("cpu")]

    # Fused -> param.device
    seen_devices.clear()
    opt_fused = torch.optim.AdamW([{"params": list(model.parameters()), "fused": True}])
    pretrain._restore_resume_checkpoint(
        payload, model=model, optimizer=opt_fused, scaler=None, rng=rng, order=[]
    )
    assert seen_devices == [next(model.parameters()).device]


@requires_torch
def test_resume_true_picks_the_newest_checkpoint(tmp_path, hub_dir, fakes):
    pretrain.train_arm(tiny_cfg(tmp_path, out_dir=str(tmp_path / "run")), DATA)

    resumed = pretrain.train_arm(
        tiny_cfg(tmp_path, steps=4, out_dir=str(tmp_path / "run"), resume=True), DATA
    )

    assert resumed["resume_step"] == 3  # the final checkpoint of the 3-step run
    assert resumed["checkpoints"] == ["hybrid-final-step000004"]


@requires_torch
def test_resume_without_a_checkpoint_is_a_clear_error(tmp_path, hub_dir, fakes):
    with pytest.raises(FileNotFoundError, match="holds no checkpoint"):
        pretrain.train_arm(tiny_cfg(tmp_path, resume=True), DATA)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pretrain.train_arm(
            tiny_cfg(tmp_path, resume_from=str(tmp_path / "missing.npz")), DATA
        )


@requires_torch
def test_resume_past_the_target_step_is_rejected(tmp_path, hub_dir, fakes):
    pretrain.train_arm(tiny_cfg(tmp_path), DATA)  # final checkpoint at step 3
    with pytest.raises(ValueError, match="already at step 3"):
        pretrain.train_arm(tiny_cfg(tmp_path, resume=True), DATA)


@requires_torch
def test_fp16_amp_on_cpu_is_an_error_not_a_silent_downgrade(tmp_path, hub_dir, fakes):
    cfg = tiny_cfg(tmp_path, precision="fp16-amp")
    with pytest.raises(ValueError, match="CUDA"):
        pretrain.train_arm(cfg, DATA)


@requires_torch
def test_unknown_arm_is_rejected(tmp_path, hub_dir, fakes):
    with pytest.raises(ValueError, match="unknown arm"):
        pretrain.train_arm(tiny_cfg(tmp_path, arm="mamba"), DATA)


# ---------------------------------------------------------------------------
# packed-window split and batching on small streams (C1 smoke edge case)
# ---------------------------------------------------------------------------


@requires_torch
def test_single_window_split_keeps_the_only_window_as_training_data():
    inputs = torch.arange(4).reshape(1, 4)
    targets = inputs + 1
    train_x, train_y, val_x, val_y = pretrain._split_windows(inputs, targets, 0.1)
    # inputs[:-0] is inputs[:0]: an empty training set. The explicit branch
    # keeps the only window, and validates on it (nothing can be held out).
    assert train_x.shape == (1, 4)
    assert train_y.shape == (1, 4)
    assert torch.equal(train_x, inputs)
    assert torch.equal(val_x, inputs)
    assert torch.equal(val_y, targets)


@requires_torch
@pytest.mark.parametrize(
    "n_windows,val_fraction,n_train,n_val",
    [(2, 0.1, 1, 1), (5, 0.1, 4, 1), (10, 0.5, 5, 5), (3, 0.0, 2, 1)],
)
def test_window_split_keeps_at_least_one_training_window(
    n_windows, val_fraction, n_train, n_val
):
    inputs = torch.arange(n_windows * 4).reshape(n_windows, 4)
    train_x, train_y, val_x, val_y = pretrain._split_windows(
        inputs, inputs + 1, val_fraction
    )
    assert train_x.shape[0] == n_train
    assert val_x.shape[0] == n_val
    assert train_x.shape[0] + val_x.shape[0] == n_windows
    assert train_y.shape == train_x.shape
    assert val_y.shape == val_x.shape


def test_next_batch_indices_never_pops_past_the_buffer():
    rng = np.random.default_rng(0)
    order: list[int] = []
    # one training window, batch 8: a one-item batch, never an IndexError
    assert pretrain._next_batch_indices(order, rng, 1, 8) == [0]
    assert order == []
    assert pretrain._next_batch_indices(order, rng, 1, 8) == [0]  # next epoch


def test_next_batch_indices_returns_full_batches_when_data_suffices():
    rng = np.random.default_rng(0)
    batch = pretrain._next_batch_indices([], rng, 10, 4)
    assert len(batch) == 4
    assert len(set(batch)) == 4  # no window repeats inside one batch


def test_next_batch_indices_rejects_an_empty_training_set():
    with pytest.raises(ValueError, match="no training windows"):
        pretrain._next_batch_indices([], np.random.default_rng(0), 0, 4)


# ---------------------------------------------------------------------------
# memory-safe byte path + ids_cache + batched eval
# ---------------------------------------------------------------------------


def test_encode_ids_byte_path_is_a_uint8_view_not_a_list():
    class ByteFrontend:
        kind = "byte"

    payload = bytes(range(256))
    ids = pretrain._encode_ids(ByteFrontend(), payload)
    assert isinstance(ids, np.ndarray)
    assert ids.dtype == np.uint8
    assert ids.tobytes() == payload
    # zero-copy: the array is a view over the payload, not 256 boxed ints
    assert ids.base is payload or np.shares_memory(ids, np.frombuffer(payload, np.uint8))


def test_packed_windows_preserve_the_byte_dtype():
    ids = np.frombuffer(bytes(range(64)), dtype=np.uint8)
    windows = pretrain._packed_windows(ids, seq_len=8)
    assert windows.dtype == np.uint8
    assert windows.shape == (64 // 9, 9)
    # non-byte ids keep their dtype too (never forced through uint8)
    bpe = np.arange(64, dtype=np.int64)
    assert pretrain._packed_windows(bpe, seq_len=8).dtype == np.int64


@requires_torch
def test_ids_cache_is_reused_without_reading_or_encoding_the_payload(
    tmp_path, hub_dir, fakes, monkeypatch
):
    cache = np.frombuffer(DATA, dtype=np.uint8)  # read-only view, like a memmap

    def boom(*args, **kwargs):
        raise AssertionError("ids_cache must skip _as_bytes/_encode_ids")

    monkeypatch.setattr(pretrain, "_as_bytes", boom)
    monkeypatch.setattr(pretrain, "_encode_ids", boom)
    metrics = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", extras={"n_heads": 2, "promote_every": 2}),
        None,
        ids_cache=cache,
    )
    assert metrics["ids_source"] == "ids_cache"
    assert math.isfinite(metrics["loss"])
    assert metrics["checkpoints"]


@requires_torch
def test_ids_cache_rejects_bad_shapes_and_out_of_range_byte_ids(tmp_path, hub_dir, fakes):
    cfg = tiny_cfg(tmp_path, arm="window", extras={"n_heads": 2, "promote_every": 2})
    with pytest.raises(ValueError, match="1-D"):
        pretrain.train_arm(cfg, None, ids_cache=np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="empty"):
        pretrain.train_arm(cfg, None, ids_cache=np.zeros(0, dtype=np.uint8))
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        pretrain.train_arm(cfg, None, ids_cache=np.array([0, 256], dtype=np.int64))


@requires_torch
def test_batched_eval_matches_the_per_window_loop(tmp_path, hub_dir, fakes):
    """Batch 16 vs one window at a time: same per-window mean/SE semantics."""
    base = {"n_heads": 2, "promote_every": 2}
    one = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", out_dir=str(tmp_path / "one"),
                 extras={**base, "eval_batch": 1}),
        DATA,
    )
    many = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", out_dir=str(tmp_path / "many"),
                 extras={**base, "eval_batch": 16}),
        DATA,
    )
    assert many["eval"]["batch"] == 16
    assert one["eval_windows_total"] == many["eval_windows_total"]
    assert one["eval_windows_used"] == many["eval_windows_used"]
    assert many["bpb"] == pytest.approx(one["bpb"], abs=1e-6)
    assert many["bpb_se"] == pytest.approx(one["bpb_se"], abs=1e-6)


@requires_torch
def test_eval_actually_batches_and_subsamples(tmp_path, hub_dir, fakes, monkeypatch):
    shapes: list[tuple[int, ...]] = []
    original = pretrain.ArmModel.forward

    def recording(self, ids):
        if not self.training:  # eval only: the promotion's validation pass
            shapes.append(tuple(ids.shape))
        return original(self, ids)

    monkeypatch.setattr(pretrain.ArmModel, "forward", recording)
    metrics = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window",
                 extras={"n_heads": 2, "promote_every": 2, "eval_batch": 2}),
        DATA,
    )
    total = metrics["eval_windows_total"]
    expected = [(min(2, total - i), 8) for i in range(0, total, 2)]
    promotions = len(metrics["eval"]["per_promotion"])  # step 2 + final step 3
    assert shapes == expected * promotions  # really fed B windows per forward
    assert metrics["eval_windows_used"] == total
    assert metrics["eval"]["subsampled"] is False

    shapes.clear()
    capped = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", out_dir=str(tmp_path / "capped"),
                 extras={"n_heads": 2, "promote_every": 2, "eval_max_windows": 1}),
        DATA,
    )
    assert capped["eval_windows_total"] == total
    assert capped["eval_windows_used"] == 1
    assert capped["eval"]["subsampled"] is True
    assert capped["eval"]["stride"] == total  # every total-th window from 0


@requires_torch
def test_invalid_eval_batch_or_cap_is_rejected(tmp_path, hub_dir, fakes):
    for extras in ({"eval_batch": 0}, {"eval_max_windows": 0}):
        cfg = tiny_cfg(
            tmp_path, arm="window", extras={"n_heads": 2, "promote_every": 2, **extras}
        )
        with pytest.raises(ValueError, match="must be >= 1"):
            pretrain.train_arm(cfg, DATA)


@requires_torch
def test_resume_with_ids_cache_reproduces_the_unbroken_run(tmp_path, hub_dir, fakes):
    cache = np.frombuffer(DATA, dtype=np.uint8)
    full = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", steps=4, out_dir=str(tmp_path / "full")),
        DATA,
        ids_cache=cache,
    )
    mid = hub.pull(hub.load_manifest(full["checkpoints"][0]))
    resumed = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            arm="window",
            steps=4,
            out_dir=str(tmp_path / "resumed"),
            resume_from=str(mid),
        ),
        None,
        ids_cache=cache,
    )
    assert resumed["resume_step"] == 2
    assert resumed["bpb"] == full["bpb"]
    assert resumed["val_loss"] == full["val_loss"]
    assert resumed["eval_windows_total"] == full["eval_windows_total"]


@requires_torch
def test_tiny_stream_smaller_than_the_batch_still_trains(
    tmp_path, hub_dir, fakes, monkeypatch
):
    """n_train < batch_size: short batches with real shapes, no IndexError."""
    shapes = []
    original = pretrain.ArmModel.forward

    def recording(self, ids):
        shapes.append(tuple(ids.shape))
        return original(self, ids)

    monkeypatch.setattr(pretrain.ArmModel, "forward", recording)
    # 3 bytes tile to 24 -> 2 windows of seq_len+1=9 -> 1 train window < batch 8
    metrics = pretrain.train_arm(
        tiny_cfg(tmp_path, batch_size=8, steps=2), b"abc"
    )
    assert shapes[:2] == [(1, 8), (1, 8)]  # two short training batches
    assert shapes[2:] == [(1, 8)]  # the promotion's validation pass
    assert metrics["steps"] == 2
    assert all(math.isfinite(loss) for loss in metrics["loss_tail"])



# ---------------------------------------------------------------------------
# §4.4 parity contracts reported by train_arm (W-C9)
# ---------------------------------------------------------------------------

#: Contracted parity checks per arm, and the kind each entry must carry.
PARITY_KINDS = {
    "window": {"window": "window"},
    "hybrid": {"chunkwise_vs_sequential": "delta_chunkwise_vs_sequential"},
    "tmt0": {
        "trace_vs_bptt_within_layer": "tmt0_trace_within_layer",
        "trace_vs_bptt_end_to_end": "tmt0_trace_end_to_end",
    },
}

#: Checks recorded as PRICED (measured, no tol/pass, never gated) - LOCKED
#: 2026-12-17: within-layer is the gate, end-to-end is priced.
PARITY_PRICED = {"tmt0": {"trace_vs_bptt_end_to_end"}}


@requires_torch
def test_every_arm_reports_its_parity_checks(tmp_path, hub_dir):
    """Real assembled blocks (no fakes): every parity kind is present."""
    for arm, expected in PARITY_KINDS.items():
        metrics = pretrain.train_arm(
            tiny_cfg(tmp_path, arm=arm, out_dir=str(tmp_path / arm)), DATA
        )
        parity = metrics["parity"]
        priced = PARITY_PRICED.get(arm, set())
        assert set(parity) == set(expected), arm
        for name, kind in expected.items():
            entry = parity[name]
            assert entry["kind"] == kind
            if kind == "window":
                # no recurrent parity contract: recorded as n/a, never omitted
                assert entry == {
                    "kind": "window",
                    "pass": None,
                    "reason": "n/a - no recurrent parity contract",
                }
                assert metrics["parity_pass"] is None
                assert metrics["parity_tol"] == {}
                continue
            assert isinstance(entry["value"], float) and math.isfinite(entry["value"])
            if name in priced:
                # PRICED: the value is recorded, but it has no tol and no
                # pass/fail - it is a cost, not a correctness gate.
                assert entry["gated"] is False
                assert entry["pass"] is None
                assert "tol" not in entry
                assert name not in metrics["parity_tol"]
                continue
            # GATED: dtype-aware tol, pass computed from it
            assert entry["gated"] is True
            assert entry["tol"] == 1e-4  # fp32
            assert entry["pass"] == (entry["value"] <= entry["tol"])
            assert metrics["parity_tol"][name] == entry["tol"]

        # parity_pass is computed over GATED checks only: the priced entry
        # never flips it to false, and never turns it into None either.
        gated_outcomes = [
            entry["pass"] for entry in parity.values() if entry.get("gated", True)
        ]
        expected_pass = (
            None if any(o is None for o in gated_outcomes) else all(gated_outcomes)
        )
        assert metrics["parity_pass"] == expected_pass, arm
        if arm == "tmt0":
            assert metrics["parity_pass"] is True  # within-layer passes on the probe
            assert parity["trace_vs_bptt_end_to_end"]["pass"] is None

    # TMT0 split (F7): within-layer exactness is gated and passes; the
    # cross-layer gap is reported as a larger, separate number - not hidden,
    # and priced (no tol, no pass/fail).
    tmt0 = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="tmt0", out_dir=str(tmp_path / "tmt0_split")), DATA
    )["parity"]
    assert tmt0["trace_vs_bptt_within_layer"]["pass"] is True
    assert tmt0["trace_vs_bptt_end_to_end"]["gated"] is False
    assert tmt0["trace_vs_bptt_end_to_end"]["pass"] is None
    assert "tol" not in tmt0["trace_vs_bptt_end_to_end"]
    assert (
        tmt0["trace_vs_bptt_end_to_end"]["value"]
        > tmt0["trace_vs_bptt_within_layer"]["value"]
    )


@requires_torch
def test_broken_delta_fails_parity_and_parity_pass(tmp_path, hub_dir, monkeypatch):
    """A wrong chunkwise scale must fail the check - never swallowed."""
    from tmt3.core.delta_block import DeltaBlock

    original = DeltaBlock.chunkwise

    def wrong_scale(self, x, state=None):
        out, new_state = original(self, x, state)
        return out * 2.0, new_state

    monkeypatch.setattr(DeltaBlock, "chunkwise", wrong_scale)
    metrics = pretrain.train_arm(tiny_cfg(tmp_path), DATA)

    entry = metrics["parity"]["chunkwise_vs_sequential"]
    assert entry["pass"] is False
    assert entry["value"] > entry["tol"]
    assert metrics["parity_pass"] is False
    # reported, not raised: the arm still trained and checkpointed
    assert metrics["checkpoints"]


@requires_torch
def test_rel_err_non_finite_is_inf_never_nan():
    """A NaN/Inf input or result is inf: ``max(worst, nan)`` must not keep 0.0."""
    finite = torch.ones(3)
    assert pretrain._rel_err(finite, finite) == 0.0
    nan = finite.clone()
    nan[1] = float("nan")
    inf = finite.clone()
    inf[0] = float("inf")
    assert pretrain._rel_err(nan, finite) == math.inf
    assert pretrain._rel_err(finite, nan) == math.inf
    assert pretrain._rel_err(inf, finite) == math.inf


@requires_torch
def test_nan_chunkwise_output_is_a_parity_fail_not_a_pass(
    tmp_path, hub_dir, monkeypatch
):
    """A NaN chunkwise output fails the gated delta parity - never a pass."""
    from tmt3.core.delta_block import DeltaBlock

    original = DeltaBlock.chunkwise

    def nan_chunkwise(self, x, state=None):
        out, new_state = original(self, x, state)
        return out * float("nan"), new_state

    monkeypatch.setattr(DeltaBlock, "chunkwise", nan_chunkwise)
    metrics = pretrain.train_arm(tiny_cfg(tmp_path), DATA)

    entry = metrics["parity"]["chunkwise_vs_sequential"]
    assert entry["pass"] is False
    assert entry["value"] == math.inf  # never NaN, never 0.0
    assert metrics["parity_pass"] is False
    # the written metrics artefact stays strict JSON (no NaN/Infinity literals)
    saved = json.loads(
        (tmp_path / "run" / "metrics_hybrid.json").read_text(),
        parse_constant=lambda constant: pytest.fail(f"non-strict JSON: {constant}"),
    )
    assert saved["parity"]["chunkwise_vs_sequential"]["value"] == "non-finite(inf)"


def test_priced_parity_keeps_a_non_finite_value_without_gating():
    """TMT0 end-to-end records inf as priced: no tol, no pass, never gates."""
    entry = pretrain._parity_entry("tmt0_trace_end_to_end", math.inf, gated=False)
    assert entry["gated"] is False
    assert entry["pass"] is None
    assert "tol" not in entry
    assert entry["value"] == math.inf


@requires_torch
def test_prenorm_keeps_a_deep_hybrid_arm_finite(tmp_path):
    """12 hybrid layers at a shape that NaN'd when the block input was not normed."""
    cfg = pretrain.PretrainConfig(
        arm="hybrid",
        d_model=32,
        n_layers=12,
        d_ff=64,
        window=16,
        chunk=8,
        seq_len=64,
        batch_size=1,
        vocab="byte",
        precision="fp32",
        out_dir=str(tmp_path / "prenorm"),
        extras={"n_heads": 8},
    )
    torch.manual_seed(0)
    model = pretrain.ArmModel(cfg)
    ids = torch.randint(0, 256, (1, cfg.seq_len))
    logits = model(ids)
    assert bool(torch.isfinite(logits).all())
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), ids.reshape(-1))
    assert math.isfinite(float(loss.detach()))
    loss.backward()
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    assert grads
    assert all(bool(torch.isfinite(grad).all()) for grad in grads)


@requires_torch
def test_prenorm_feeds_the_block_a_normalized_input(tmp_path, monkeypatch):
    """The sequence-mixing block reads RMSNorm(x), not the raw residual stream."""
    cfg = tiny_cfg(tmp_path)
    torch.manual_seed(0)
    model = pretrain.ArmModel(cfg)
    ids = torch.randint(0, 256, (1, cfg.seq_len))
    captured = {}
    original = pretrain._BlockHolder.forward

    def recording(self, x):
        captured.setdefault("first_block_input", x.detach().clone())
        return original(self, x)

    monkeypatch.setattr(pretrain._BlockHolder, "forward", recording)
    model(ids)

    expected = model.norms[0](model.frontend.embed(ids))
    assert torch.allclose(captured["first_block_input"], expected)


@requires_torch
def test_parity_tolerance_is_dtype_aware(tmp_path, hub_dir):
    """fp32 is judged at 1e-4, fp16/bfloat16 at 1e-3 (§4.4, bench_kernel rule)."""
    assert pretrain.parity_tolerance("fp32") == 1e-4
    assert pretrain.parity_tolerance("float32") == 1e-4
    assert pretrain.parity_tolerance("fp16-amp") == 1e-3
    assert pretrain.parity_tolerance("float16") == 1e-3
    assert pretrain.parity_tolerance("bfloat16") == 1e-3

    fp32 = pretrain.train_arm(tiny_cfg(tmp_path), DATA)
    assert fp32["parity"]["chunkwise_vs_sequential"]["tol"] == 1e-4

    # fp16-amp is a T4-only profile (CPU rejects it before parity runs), so
    # the report is exercised directly with the fp16 precision: the same
    # assembled block is judged at 1e-3.
    cfg = tiny_cfg(tmp_path, precision="fp16-amp", out_dir=str(tmp_path / "fp16"))
    model = pretrain.ArmModel(cfg)
    report = pretrain._parity_report(model, cfg, torch.device("cpu"), use_amp=False)
    assert report["chunkwise_vs_sequential"]["tol"] == 1e-3

    # TMT0: dtype-awareness applies to the GATED within-layer check only; the
    # priced end-to-end entry never carries a tol (half precision included).
    cfg = tiny_cfg(
        tmp_path, arm="tmt0", precision="fp16-amp", out_dir=str(tmp_path / "fp16_tmt0")
    )
    model = pretrain.ArmModel(cfg)
    report = pretrain._parity_report(model, cfg, torch.device("cpu"), use_amp=False)
    assert report["trace_vs_bptt_within_layer"]["tol"] == 1e-3
    priced = report["trace_vs_bptt_end_to_end"]
    assert priced["gated"] is False
    assert priced["pass"] is None
    assert "tol" not in priced


@requires_torch
def test_bakeoff_runner_consumes_the_reported_parity(tmp_path, hub_dir):
    """The runner's normalize_parity reads the entries (float bridge) + tol."""
    tools = Path(__file__).resolve().parents[1] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    import run_bakeoff

    metrics = pretrain.train_arm(tiny_cfg(tmp_path), DATA)
    parity = run_bakeoff.normalize_parity(metrics, "hybrid")
    assert parity["status"] == "MEASURED"
    assert parity["pass"] is True
    check = parity["checks"]["chunkwise_vs_sequential"]
    assert check["tol_source"].startswith("arm override")
    assert check["value"] == metrics["parity"]["chunkwise_vs_sequential"]["value"]


# ---------------------------------------------------------------------------
# delta kernel selection (Arm B: FLA Triton chunkwise, scale=1.0, FP32 state)
# ---------------------------------------------------------------------------


@requires_torch
def test_delta_kernel_default_is_reported_as_reference(tmp_path, hub_dir):
    metrics = pretrain.train_arm(tiny_cfg(tmp_path), DATA)
    assert metrics["delta_kernel"] == {
        "requested": "reference",
        "used": "reference",
        "reason": None,
    }


@requires_torch
def test_fla_delta_kernel_on_cpu_falls_back_and_is_reported(tmp_path, hub_dir):
    """Requesting the FLA kernel without CUDA records why - never silent."""
    cfg = tiny_cfg(
        tmp_path,
        extras={"n_heads": 2, "promote_every": 2, "delta_kernel": "fla"},
    )
    metrics = pretrain.train_arm(cfg, DATA)

    report = metrics["delta_kernel"]
    assert set(report) == {"requested", "used", "reason"}
    assert report["requested"] == "fla"
    assert report["used"] == "reference"  # CPU cannot run the Triton kernel
    assert report["reason"] and "CUDA" in report["reason"]
    # the arm still trained on the reference fallback and reported its parity
    assert metrics["checkpoints"]
    assert metrics["parity"]["chunkwise_vs_sequential"]["pass"] is True


@requires_torch
def test_unknown_delta_kernel_is_rejected(tmp_path):
    cfg = tiny_cfg(tmp_path, extras={"n_heads": 2, "delta_kernel": "triton"})
    with pytest.raises(ValueError, match="delta_kernel"):
        pretrain.train_arm(cfg, DATA)


# ---------------------------------------------------------------------------
# torch.compile support (default mode; CPU tests use backend="eager")
# ---------------------------------------------------------------------------


def _compile_extras(**overrides):
    extras = {
        "n_heads": 2,
        "promote_every": 2,
        "torch_compile": True,
        "torch_compile_backend": "eager",  # CPU: real torch.compile, fast backend
    }
    extras.update(overrides)
    return extras


@requires_torch
def test_torch_compile_is_off_by_default(tmp_path, hub_dir, fakes):
    metrics = pretrain.train_arm(tiny_cfg(tmp_path), DATA)
    assert metrics["torch_compile"] is False
    assert metrics["torch_compile_backend"] is None


@requires_torch
def test_torch_compile_eager_checkpoint_strips_prefix_and_resumes(tmp_path, hub_dir):
    """Compiled run: finite training, unprefixed checkpoint names, exact resume."""
    extras = _compile_extras()
    metrics = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", steps=3, extras=extras), DATA
    )
    assert metrics["torch_compile"] is True
    assert metrics["torch_compile_backend"] == "eager"
    assert all(math.isfinite(loss) for loss in metrics["loss_tail"])

    final = hub.load_checkpoint(hub.pull(hub.load_manifest(metrics["checkpoints"][-1])))
    assert final.params and final.optimizer
    assert not [name for name in final.params if name.startswith("_orig_mod.")]
    # the saved names are exactly the eager module's names (the checkpoint
    # format is shared between compiled and eager runs)
    eager = pretrain.ArmModel(tiny_cfg(tmp_path, arm="window", steps=3, extras=extras))
    assert set(final.params) == set(dict(eager.named_parameters()))

    # A compiled run resumed from a compiled checkpoint reproduces the
    # unbroken run: weights and AdamW moments are bit-identical.
    mid = hub.pull(hub.load_manifest(metrics["checkpoints"][0]))  # step 2
    full = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", steps=4, extras=extras,
                 out_dir=str(tmp_path / "full")),
        DATA,
    )
    resumed = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", steps=4, extras=extras,
                 out_dir=str(tmp_path / "resumed"), resume_from=str(mid)),
        DATA,
    )
    assert resumed["resume_step"] == 2
    assert resumed["resume_notes"] == []
    assert resumed["bpb"] == full["bpb"]
    full_final = hub.load_checkpoint(hub.pull(hub.load_manifest(full["checkpoints"][-1])))
    resumed_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(resumed["checkpoints"][-1]))
    )
    assert set(resumed_final.params) == set(full_final.params)
    for name in full_final.params:
        assert np.array_equal(resumed_final.params[name], full_final.params[name]), name
    assert set(resumed_final.optimizer) == set(full_final.optimizer)
    for name in full_final.optimizer:
        assert np.array_equal(
            resumed_final.optimizer[name], full_final.optimizer[name]
        ), name


@requires_torch
def test_restore_resume_checkpoint_places_step_on_param_device_when_fused(monkeypatch):
    """Fused AdamW keeps state['step'] on param.device; non-fused uses CPU."""
    model = torch.nn.Linear(2, 2, bias=False)
    rng = np.random.default_rng(0)
    payload = hub.Checkpoint(
        params={"weight": np.ones((2, 2), dtype=np.float32)},
        optimizer={
            "weight.step": np.array(5.0, dtype=np.float32),
            "weight.exp_avg": np.zeros((2, 2), dtype=np.float32),
            "weight.exp_avg_sq": np.zeros((2, 2), dtype=np.float32),
        },
        rng_state=rng.bit_generator.state,
        stream_pos=16,
        step=5,
        extra_state={},
    )
    seen_devices: list = []
    real_tensor = torch.tensor

    def spy_tensor(val, *args, device=None, **kwargs):
        seen_devices.append(device)
        return real_tensor(val, *args, device="cpu", **kwargs)

    monkeypatch.setattr(torch, "tensor", spy_tensor)

    # Non-fused -> CPU
    opt_plain = torch.optim.AdamW([{"params": list(model.parameters()), "fused": False}])
    pretrain._restore_resume_checkpoint(
        payload, model=model, optimizer=opt_plain, scaler=None, rng=rng, order=[]
    )
    assert seen_devices == [torch.device("cpu")]

    # Fused -> param.device
    seen_devices.clear()
    opt_fused = torch.optim.AdamW([{"params": list(model.parameters()), "fused": True}])
    pretrain._restore_resume_checkpoint(
        payload, model=model, optimizer=opt_fused, scaler=None, rng=rng, order=[]
    )
    assert seen_devices == [next(model.parameters()).device]


@requires_torch
def test_eager_checkpoint_resumes_a_compiled_run(tmp_path, hub_dir):
    """Compiled and eager runs share one checkpoint format (both directions)."""
    eager = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", steps=3, out_dir=str(tmp_path / "eager")),
        DATA,
    )
    mid = hub.pull(hub.load_manifest(eager["checkpoints"][0]))  # step 2, unprefixed
    compiled = pretrain.train_arm(
        tiny_cfg(tmp_path, arm="window", steps=3, extras=_compile_extras(),
                 out_dir=str(tmp_path / "compiled"), resume_from=str(mid)),
        DATA,
    )
    assert compiled["resume_step"] == 2
    assert compiled["resume_notes"] == []
    assert compiled["torch_compile"] is True
    assert math.isfinite(compiled["loss"])


# ---------------------------------------------------------------------------
# gradient accumulation (micro_batch x grad_accum)
# ---------------------------------------------------------------------------


_PRE_GRAD_ACCUM_LOSSES = [5.551732063293457, 5.482640266418457, 5.473512172698975]


@requires_torch
def test_micro_batch_gradient_average_equals_combined_batch_gradient():
    """grad(mean(loss_micro_0, loss_micro_1)) == grad(loss_combined)."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 5)
    )
    x = torch.randn(8, 4, 6)
    y = torch.randint(0, 5, (8, 4))

    def loss_fn(inputs, targets):
        logits = model(inputs)
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
        )

    combined_loss = loss_fn(x, y)
    micro_losses = (loss_fn(x[:4], y[:4]), loss_fn(x[4:], y[4:]))
    assert ((micro_losses[0] + micro_losses[1]) / 2).item() == pytest.approx(
        combined_loss.item(), rel=1e-5, abs=1e-6
    )

    model.zero_grad(set_to_none=True)
    combined_loss.backward()
    combined_grads = [p.grad.detach().clone() for p in model.parameters()]

    model.zero_grad(set_to_none=True)
    for micro_loss in micro_losses:
        (micro_loss / 2).backward()
    accumulated_grads = [p.grad.detach().clone() for p in model.parameters()]

    for accumulated, combined in zip(accumulated_grads, combined_grads):
        assert torch.allclose(accumulated, combined, rtol=1e-5, atol=1e-6)


@requires_torch
def test_grad_accum_parity_matches_one_combined_batch(tmp_path, hub_dir, fakes):
    """batch_size 4 x grad_accum 2 == batch_size 8 x 1 (same 8 windows/step)."""
    base_extras = {"n_heads": 2, "promote_every": 2}
    combined = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            batch_size=8,
            steps=3,
            out_dir=str(tmp_path / "combined"),
            extras=dict(base_extras),
        ),
        DATA,
    )
    accumulated = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            batch_size=4,
            steps=3,
            out_dir=str(tmp_path / "accumulated"),
            extras={**base_extras, "grad_accum": 2},
        ),
        DATA,
    )

    assert combined["grad_accum"] == 1
    assert accumulated["grad_accum"] == 2
    assert combined["optimizer_steps"] == accumulated["optimizer_steps"] == 3
    assert combined["skipped_steps"] == accumulated["skipped_steps"] == 0
    # tokens_seen counts every micro-batch token; both see 3 * 8 * 8.
    assert combined["tokens"] == accumulated["tokens"] == 3 * 8 * 8
    # one loss per optimizer step, not per micro-batch
    assert len(accumulated["loss_tail"]) == 3
    assert accumulated["checkpoints"] == [
        "hybrid-step000002",
        "hybrid-final-step000003",
    ]
    for combined_loss, accumulated_loss in zip(
        combined["loss_tail"], accumulated["loss_tail"]
    ):
        assert accumulated_loss == pytest.approx(combined_loss, rel=1e-5, abs=1e-7)

    combined_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(combined["checkpoints"][-1]))
    )
    accumulated_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(accumulated["checkpoints"][-1]))
    )
    assert set(combined_final.params) == set(accumulated_final.params)
    for name in combined_final.params:
        assert np.allclose(
            accumulated_final.params[name],
            combined_final.params[name],
            rtol=1e-5,
            atol=1e-6,
        ), name


@requires_torch
def test_grad_accum_one_is_identical_to_pre_change_and_default(
    tmp_path, hub_dir, fakes
):
    """grad_accum=1 must leave the pre-change single-batch path bit-identical."""
    explicit = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            out_dir=str(tmp_path / "explicit"),
            extras={"n_heads": 2, "promote_every": 2, "grad_accum": 1},
        ),
        DATA,
    )
    default = pretrain.train_arm(
        tiny_cfg(tmp_path, out_dir=str(tmp_path / "default")), DATA
    )
    assert explicit["grad_accum"] == default["grad_accum"] == 1
    assert explicit["loss_tail"] == default["loss_tail"] == _PRE_GRAD_ACCUM_LOSSES

    explicit_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(explicit["checkpoints"][-1]))
    )
    default_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(default["checkpoints"][-1]))
    )
    for name in explicit_final.params:
        assert np.array_equal(
            explicit_final.params[name], default_final.params[name]
        ), name
    # Representative pre-change parameter sums (captured before grad_accum).
    expected_sums = {
        "blocks.0.p0": 0.8591964214574546,
        "blocks.3.p0": 3.89862378872931,
        "final_norm.weight": 16.129783272743225,
        "frontend.embedding.weight": 27.286793302977458,
        "mlps.3.up.weight": -0.19414350669831038,
    }
    for name, expected in expected_sums.items():
        value = float(np.asarray(explicit_final.params[name], dtype=np.float64).sum())
        assert value == pytest.approx(expected, rel=1e-7, abs=1e-9)


@requires_torch
def test_grad_accum_must_be_positive(tmp_path, hub_dir, fakes):
    cfg = tiny_cfg(
        tmp_path, extras={"n_heads": 2, "promote_every": 2, "grad_accum": 0}
    )
    with pytest.raises(ValueError, match="grad_accum"):
        pretrain.train_arm(cfg, DATA)


@requires_torch
def test_grad_accum_skipped_step_counts_once_per_optimizer_step(
    tmp_path, hub_dir, fakes, monkeypatch
):
    calls = {"n": 0}

    def fake_apply(scaler, optimizer, clip, parameters):
        calls["n"] += 1
        if calls["n"] == 1:
            return False
        torch.nn.utils.clip_grad_norm_(parameters, clip)
        optimizer.step()
        return True

    monkeypatch.setattr(pretrain, "_apply_optimizer_step", fake_apply)
    metrics = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            batch_size=4,
            steps=3,
            extras={"n_heads": 2, "promote_every": 2, "grad_accum": 2},
        ),
        DATA,
    )
    assert calls["n"] == 3  # once per optimizer step, not once per micro-batch
    assert metrics["optimizer_steps"] == 2
    assert metrics["skipped_steps"] == 1
    assert metrics["tokens"] == 3 * 4 * 2 * 8
    assert len(metrics["loss_tail"]) == 3


@requires_torch
def test_grad_accum_resume_reproduces_the_unbroken_run(tmp_path, hub_dir, fakes):
    extras = {"n_heads": 2, "promote_every": 2, "grad_accum": 2}
    full = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            batch_size=4,
            steps=4,
            out_dir=str(tmp_path / "full"),
            extras=extras,
        ),
        DATA,
    )
    mid = hub.pull(hub.load_manifest(full["checkpoints"][0]))  # optimizer step 2
    resumed = pretrain.train_arm(
        tiny_cfg(
            tmp_path,
            batch_size=4,
            steps=4,
            out_dir=str(tmp_path / "resumed"),
            extras=extras,
            resume_from=str(mid),
        ),
        DATA,
    )
    assert resumed["resume_step"] == 2
    assert resumed["resume_notes"] == []
    assert resumed["tokens"] == full["tokens"] == 4 * 4 * 2 * 8
    full_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(full["checkpoints"][-1]))
    )
    resumed_final = hub.load_checkpoint(
        hub.pull(hub.load_manifest(resumed["checkpoints"][-1]))
    )
    for name in full_final.params:
        assert np.array_equal(
            resumed_final.params[name], full_final.params[name]
        ), name
    for name in full_final.optimizer:
        assert np.array_equal(
            resumed_final.optimizer[name], full_final.optimizer[name]
        ), name


@requires_torch
def test_restore_resume_checkpoint_places_step_on_param_device_when_fused(monkeypatch):
    """Fused AdamW keeps state['step'] on param.device; non-fused uses CPU."""
    model = torch.nn.Linear(2, 2, bias=False)
    rng = np.random.default_rng(0)
    payload = hub.Checkpoint(
        params={"weight": np.ones((2, 2), dtype=np.float32)},
        optimizer={
            "weight.step": np.array(5.0, dtype=np.float32),
            "weight.exp_avg": np.zeros((2, 2), dtype=np.float32),
            "weight.exp_avg_sq": np.zeros((2, 2), dtype=np.float32),
        },
        rng_state=rng.bit_generator.state,
        stream_pos=16,
        step=5,
        extra_state={},
    )
    seen_devices: list = []
    real_tensor = torch.tensor

    def spy_tensor(val, *args, device=None, **kwargs):
        seen_devices.append(device)
        return real_tensor(val, *args, device="cpu", **kwargs)

    monkeypatch.setattr(torch, "tensor", spy_tensor)

    # Non-fused -> CPU
    opt_plain = torch.optim.AdamW([{"params": list(model.parameters()), "fused": False}])
    pretrain._restore_resume_checkpoint(
        payload, model=model, optimizer=opt_plain, scaler=None, rng=rng, order=[]
    )
    assert seen_devices == [torch.device("cpu")]

    # Fused -> param.device
    seen_devices.clear()
    opt_fused = torch.optim.AdamW([{"params": list(model.parameters()), "fused": True}])
    pretrain._restore_resume_checkpoint(
        payload, model=model, optimizer=opt_fused, scaler=None, rng=rng, order=[]
    )
    assert seen_devices == [next(model.parameters()).device]
