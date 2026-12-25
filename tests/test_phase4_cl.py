"""Gate tests for the Phase 4a continual-learning harness.

CPU-only and fast where possible: LoRA/hotswap/optimizer/derived-metric tests
use the tiny ArmModel, fake logprobs or synthetic fixtures; the CLI smoke test
runs the tiny model (never the 49M base) over a small fixture corpus.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
for _entry in (REPO_ROOT / "src", TOOLS):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import run_phase4_cl as phase4  # noqa: E402
from tmt3 import checkpoint_hub as hub  # noqa: E402
from tmt3.cl import data as cl_data  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402
from tmt3.cl import lora as cl_lora  # noqa: E402
from tmt3.cl import retrieval as cl_retrieval  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.cl import upload as cl_upload  # noqa: E402
from tmt3.config import hash_payload  # noqa: E402
from tmt3.store.embedding import HashingEmbedder  # noqa: E402
from tmt3.store.minilm import EmbedderInputTooLong  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(
    torch is None,
    reason="torch not installed; set TMT_TORCH_SITE to the offline CPU build",
)


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------
def _text(seed: int, n: int) -> bytes:
    rng = np.random.default_rng(int(seed))
    alphabet = np.frombuffer(
        b"abcdefghijklmnopqrstuvwxyz      ,.;:!?0123456789", dtype=np.uint8
    )
    return bytes(rng.choice(alphabet, size=int(n)))


def _write_fixture_corpus(root: Path) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("t1.txt", "t2.txt", "t3.txt")):
        docs = [_text(100 + i * 100 + j, 400) for j in range(9)]
        docs.append(_text(100 + i * 100 + 99, 130_000))
        (root / name).write_bytes(b"\n\n".join(docs))
    (root / "fw_replay.txt").write_bytes(
        b"\n\n".join(_text(500 + i, 400) for i in range(3))
    )
    (root / "fw_retain_eval.txt").write_bytes(_text(600, 130_000))
    (root / "synth_train.txt").write_bytes(
        b"card|f1|T1|The sky is blue on clear days.\n"
        b"card|f2|T2|Copper conducts electricity well.\n"
        b"card|f3|T3|Ice melts at zero degrees.\n"
    )
    (root / "synth_fact_eval.txt").write_bytes(
        b"card|f9|T1|Water boils at one hundred degrees.\n"
        b"card|f10|T2|Iron rusts in damp air.\n"
        b"query|q1|f9|exact_span|The boiling point fact: |one hundred degrees\n"
        b"query|q2|f9|generation|Say: |one hundred degrees\n"
        b"query|q3|f10|exact_span|Rust fact: |damp air\n"
        b"query|q4|f10|generation|Say: |damp air\n"
    )
    manifest = {
        "files": {
            n: {"bytes": (root / n).stat().st_size}
            for n in (
                "t1.txt", "t2.txt", "t3.txt", "fw_replay.txt",
                "fw_retain_eval.txt", "synth_train.txt", "synth_fact_eval.txt",
            )
        }
    }
    (root / "phase4a_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8"
    )
    return root


def _write_fixture_probes(root: Path) -> tuple[Path, Path]:
    root = Path(root)
    eval_dir = root / "eval"
    shift_dir = root / "eval_shift"
    for d, count, base in ((eval_dir, 2, 900), (shift_dir, 1, 950)):
        d.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (d / f"probe_{i}.txt").write_bytes(_text(base + i, 130_000))
        (d / "manifest.json").write_text(json.dumps({"files": count}), encoding="utf-8")
    return eval_dir, shift_dir


@pytest.fixture()
def fixture_corpus(tmp_path):
    return _write_fixture_corpus(tmp_path / "corpus")


@pytest.fixture()
def fixture_probes(tmp_path):
    return _write_fixture_probes(tmp_path / "probes")


def _tiny_cfg(**kwargs):
    return cl_train.build_pretrain_config(
        substrate=cl_train.TINY_SUBSTRATE, seed=int(kwargs.pop("seed", 0)), **kwargs
    )


# ---------------------------------------------------------------------------
# LoRA: forward formula, hot-swap pointer-id invariance
# ---------------------------------------------------------------------------
@requires_torch
def test_lora_forward_matches_manual_formula():
    cfg = _tiny_cfg(seed=0)
    base = pretrain.ArmModel(cfg)
    reference = pretrain.ArmModel(cfg)
    reference.load_state_dict(base.state_dict())
    base.eval()
    reference.eval()

    adapters = cl_lora.attach_lora(base, rank=16, alpha=32.0, seed=7)
    assert adapters.num_parameters() == 17_408  # 2 layers x 7 projections x r=16
    state = adapters.export_adapter_state()
    gen = torch.Generator().manual_seed(123)
    for name in state:
        # Non-zero A and B so every target contributes to the forward delta.
        state[name] = torch.randn(state[name].shape, generator=gen) * 0.05
    adapters.hotswap_(state)

    scale = 32.0 / 16.0
    with torch.no_grad():
        for idx, block_lora in enumerate(adapters.blocks):
            block = base.blocks[idx].block
            mlp = base.mlps[idx]
            ref_block = reference.blocks[idx].block
            ref_mlp = reference.mlps[idx]
            d = block_lora.d_model
            for name, start, end in (
                ("qkv_q", 0, d), ("qkv_k", d, 2 * d), ("qkv_v", 2 * d, 3 * d)
            ):
                a = getattr(block_lora, f"{name}_A")
                b = getattr(block_lora, f"{name}_B")
                ref_block.qkv.weight[start:end] += scale * (b @ a)
            for target, module, ref_module in (
                ("o", block.o, ref_block.o),
                ("gate", mlp.gate, ref_mlp.gate),
                ("up", mlp.up, ref_mlp.up),
                ("down", mlp.down, ref_mlp.down),
            ):
                a = getattr(block_lora, f"{target}_A")
                b = getattr(block_lora, f"{target}_B")
                module_out = module.weight + scale * (b @ a)
                ref_module.weight.copy_(module_out)
    ids = torch.randint(0, 256, (1, 17), generator=gen)
    with torch.no_grad():
        got = base(ids)
        expected = reference(ids)
    assert torch.allclose(got, expected, atol=1e-4, rtol=1e-4)


@requires_torch
def test_lora_hotswap_preserves_pointer_ids_and_parameter_set():
    cfg = _tiny_cfg(seed=0)
    model = pretrain.ArmModel(cfg)
    adapters = cl_lora.attach_lora(model, seed=3)
    assert all(not p.requires_grad for n, p in model.named_parameters()
               if not n.startswith("lora."))
    assert all(p.requires_grad for p in model.lora.parameters())

    before = {
        name: (id(p), p.data_ptr(), tuple(p.shape), p.dtype, p.requires_grad)
        for name, p in model.lora.named_parameters()
    }
    original = adapters.export_adapter_state()
    replacement = {
        name: torch.full_like(tensor, float(i + 1) * 0.01)
        for i, (name, tensor) in enumerate(sorted(original.items()))
    }
    # Accept the `lora.` prefix as well as the relative name.
    prefixed = {f"lora.{name}": value for name, value in replacement.items()}
    adapters.hotswap_(prefixed)

    after = {
        name: (id(p), p.data_ptr(), tuple(p.shape), p.dtype, p.requires_grad)
        for name, p in model.lora.named_parameters()
    }
    assert before == after
    for name, p in model.lora.named_parameters():
        assert torch.equal(p.detach(), replacement[name])

    # Bad key set / shape is rejected all-or-nothing before mutation.
    snapshot = adapters.export_adapter_state()
    missing = dict(snapshot)
    missing.pop(next(iter(missing)))
    with pytest.raises(ValueError):
        adapters.hotswap_(missing)
    bad_shape = dict(snapshot)
    first = next(iter(bad_shape))
    bad_shape[first] = torch.zeros((1, 1))
    with pytest.raises(ValueError):
        adapters.hotswap_(bad_shape)
    for name, p in model.lora.named_parameters():
        assert torch.equal(p.detach(), snapshot[name])


# ---------------------------------------------------------------------------
# fresh optimizer / base loading
# ---------------------------------------------------------------------------
@requires_torch
def test_reset_optimizer_has_zero_moments_and_ignores_phase3_state(tmp_path):
    cfg = _tiny_cfg(seed=0)
    base = pretrain.ArmModel(cfg)
    params = {
        name: p.detach().cpu().numpy().copy()
        for name, p in base.named_parameters()
    }
    # A Phase-3-style checkpoint whose optimizer moments are deliberately huge.
    ckpt = tmp_path / "phase3_base.npz"
    hub.save_checkpoint(
        ckpt,
        params=params,
        optimizer={"dummy::m": np.full((2, 2), 99.0), "dummy::v": np.full((2, 2), 99.0)},
        rng=np.random.default_rng(0),
        stream_pos=123,
        step=61035,
    )
    model = pretrain.ArmModel(cfg)
    info = cl_train.load_base_weights(model, ckpt)
    assert info["base_optimizer_state_loaded"] is False
    assert info["base_optimizer_entries_ignored"] == 2
    for name, p in model.named_parameters():
        assert np.allclose(p.detach().numpy(), params[name])

    cl_train.attach_arm_adapters(model, "A1")
    opt, report = cl_train.build_cl_optimizer(model, "A1")
    assert opt.state == {}
    assert cl_train.optimizer_state_zero(opt)
    assert report["reset_optimizer"] is True
    assert report["fresh_optimizer"] is True
    assert report["state_entries_before_step"] == 0
    assert report["moments_zero"] is True
    assert report["lr"] == 1e-4
    assert report["weight_decay"] == 0.1
    assert report["betas"] == [0.9, 0.95]
    assert report["grad_clip"] == 1.0
    assert report["param_elements"] == sum(p.numel() for p in model.parameters())

    # A3 builds a fresh optimizer over adapters only (base frozen).
    model3 = pretrain.ArmModel(cfg)
    cl_train.load_base_weights(model3, ckpt)
    cl_train.attach_arm_adapters(model3, "A3", seed=0)
    opt3, report3 = cl_train.build_cl_optimizer(model3, "A3")
    assert opt3.state == {}
    assert report3["optimizer"] == "lora_adamw"
    assert report3["lr"] == 3e-4
    assert report3["weight_decay"] == 0.01
    assert report3["param_elements"] == 17_408
    assert report3["param_count"] == len(list(model3.lora.parameters()))


# ---------------------------------------------------------------------------
# data splits / deterministic mixing
# ---------------------------------------------------------------------------
def test_document_split_is_disjoint_and_manifest_counts_align(fixture_corpus):
    raw = b"\n\n".join(
        [f"train-doc-{i} unique payload".encode() for i in range(19)]
        + [b"eval-doc-held-out unique payload"]
    )
    train_docs, eval_docs = cl_data.split_documents(raw)
    # 20 documents total -> floor(20 * 0.9) = 18 train, 2 eval.
    assert len(train_docs) == 18
    assert len(eval_docs) == 2
    assert not (set(train_docs) & set(eval_docs))
    corpus = cl_data.load_corpus(fixture_corpus)
    train_set = {
        doc
        for name in cl_data.TASK_NAMES
        for doc in corpus.tasks[name].train_docs
    }
    for name in cl_data.TASK_NAMES:
        for doc in corpus.tasks[name].eval_docs:
            assert doc not in train_set
            assert doc not in corpus.all_training_bytes()
    for doc in corpus.fw_retain_docs:
        assert doc not in train_set
        assert doc not in corpus.all_training_bytes()
    assert corpus.synth_eval_cards
    for card in corpus.synth_eval_cards.values():
        assert card.text.encode("utf-8") not in corpus.synth_train_stream

    # A duplicated eval document is rejected by the split disjointness gate.
    bad = tmp_path_bad = fixture_corpus.parent / "bad_corpus"
    _write_fixture_corpus(bad)
    t1 = bad / "t1.txt"
    docs = cl_data.parse_documents(t1.read_bytes())
    docs[0] = docs[-1]  # eval doc also placed in train position
    t1.write_bytes(b"\n\n".join(docs))
    with pytest.raises(ValueError, match="eval document"):
        cl_data.load_corpus(bad)


def test_replay_and_synth_mix_is_deterministic_for_a_fixed_seed(fixture_corpus):
    corpus = cl_data.load_corpus(fixture_corpus)
    kwargs = dict(
        corpus=corpus, stage_index=1, steps=200, batch_size=4, grad_accum=2,
        seq_len=32, seed=7, prior_replay_ratio=0.0,
    )
    no_replay = cl_data.StageStream(**kwargs, replay_ratio=0.0)
    counts = no_replay.counts_for_steps(0, 200)
    total = 200 * 4 * 2
    assert no_replay.effective_mix["task"] == pytest.approx(0.90)
    assert no_replay.effective_mix["synth"] == pytest.approx(0.10)
    assert counts["fw_replay"] == 0
    assert counts["synth"] / total == pytest.approx(0.10, abs=0.03)
    assert counts["task"] / total == pytest.approx(0.90, abs=0.03)

    replay = cl_data.StageStream(**kwargs, replay_ratio=0.25)
    rcounts = replay.counts_for_steps(0, 200)
    assert replay.effective_mix == {
        "task": 0.65, "synth": 0.10, "fw_replay": 0.25, "prior": 0.0
    }
    assert rcounts["fw_replay"] / total == pytest.approx(0.25, abs=0.03)
    assert rcounts["synth"] / total == pytest.approx(0.10, abs=0.03)
    assert rcounts["task"] / total == pytest.approx(0.65, abs=0.03)

    same = cl_data.StageStream(**kwargs, replay_ratio=0.25)
    assert np.array_equal(replay.choices, same.choices)
    for name in cl_data.SOURCE_ORDER:
        assert np.array_equal(replay.offsets[name], same.offsets[name])
    assert np.array_equal(
        replay.batch_for_step(17)[0], same.batch_for_step(17)[0]
    )
    other_seed = cl_data.StageStream(
        corpus, stage_index=1, steps=200, batch_size=4, grad_accum=2,
        seq_len=32, seed=8, prior_replay_ratio=0.0, replay_ratio=0.25,
    )
    assert not np.array_equal(replay.choices, other_seed.choices)

    # Train streams only contain train bytes (never the held-out eval blob).
    for name in cl_data.TASK_NAMES:
        assert corpus.tasks[name].eval_bytes not in replay.sources["task"]

    # Prior-task replay is off by default and appears only when requested.
    prior = cl_data.StageStream(
        corpus, stage_index=2, steps=200, batch_size=4, grad_accum=2,
        seq_len=32, seed=7, replay_ratio=0.0, prior_replay_ratio=0.10,
    )
    pcounts = prior.counts_for_steps(0, 200)
    assert pcounts["prior"] / total == pytest.approx(0.10, abs=0.03)
    assert set(prior.effective_mix) == {"task", "synth", "fw_replay", "prior"}


def test_domain_counts_match_manifest_when_real_data_is_present():
    data_dir = REPO_ROOT / "data" / "phase4a"
    if not (data_dir / "t1.txt").is_file():
        pytest.skip("data/phase4a not present in this checkout")
    corpus = cl_data.load_corpus(data_dir)
    assert (len(corpus.tasks["T1"].train_docs), len(corpus.tasks["T1"].eval_docs)) == (14874, 1653)
    assert (len(corpus.tasks["T2"].train_docs), len(corpus.tasks["T2"].eval_docs)) == (2996, 333)
    assert (len(corpus.tasks["T3"].train_docs), len(corpus.tasks["T3"].eval_docs)) == (6048, 673)
    assert len(corpus.fw_replay_docs) == 673
    assert len(corpus.fw_retain_docs) == 406
    assert len(corpus.synth_train_cards) == 1080
    assert len(corpus.synth_eval_cards) == 64
    assert len(corpus.synth_eval_queries) == 256
    assert corpus.manifest_sha256 is not None


# ---------------------------------------------------------------------------
# CE/bpb aggregation math and derived metrics
# ---------------------------------------------------------------------------
class StartByteModel:
    """Fake logprobs oracle: p(0) depends only on the first byte of the input."""

    def logprobs(self, data: bytes) -> np.ndarray:
        b = int(data[0])
        p0 = 2.0 ** (-(b + 1))
        rest = (1.0 - p0) / 255.0
        row = np.full(256, math.log(rest), dtype=np.float64)
        row[0] = math.log(p0)
        return np.tile(row, (len(data), 1))


def test_ce_bpb_aggregation_math_with_fake_logprobs():
    blob = bytearray(120_000)
    blob[0] = 0
    blob[33_333] = 1
    blob[66_666] = 2
    fake = StartByteModel()
    train_data = b"unrelated training bytes " * 100
    result = cl_eval.evaluate_ce_sets(
        fake,
        {"dom": bytes(blob)},
        train_data=train_data,
        ngram_train=b"abcdefghij" * 100,
        max_eval_bytes=120_000,
    )
    # Slice CEs are ln2, ln4, ln8 -> mean 2 ln2 -> bpb 2.0,
    # sample SE = ln2 / sqrt(3) -> bpb SE = 1 / sqrt(3).
    assert result["status"] == "MEASURED"
    assert result["n_slices"] == 3
    assert result["n_bytes"] == 60_000
    assert result["per_domain_nats_per_byte"]["dom"] == pytest.approx(2.0 * math.log(2.0))
    assert result["per_domain_bpb"]["dom"] == pytest.approx(2.0)
    assert result["bpb"] == pytest.approx(2.0)
    assert result["se_bpb"] == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-9)
    assert result["bounds"]["dom"]["bounded_bytes"] == 120_000
    assert result["ngram_train_bytes"] == 1000
    assert "deterministic bounded sample" in result["ngram_baseline_policy"]
    assert result["overlap_guard"] is True
    assert result["overlap_guard_bytes"] == len(train_data)
    assert cl_eval.bpb_from_nats(math.log(2.0)) == pytest.approx(1.0)
    assert cl_eval.bounded_blob(b"abcdef", 3) == b"abc"
    assert cl_eval.corpus_sample_bytes(b"x" * 2_000_000) == b"x" * 1_048_576


def test_derived_metrics_on_fake_eval_points():
    def point(t1, t2, t3, retain=1.0, probe=1.5, shift=1.8, synth=4.0):
        return {
            "T1_eval": {"status": "MEASURED", "bpb": t1},
            "T2_eval": {"status": "MEASURED", "bpb": t2},
            "T3_eval": {"status": "MEASURED", "bpb": t3},
            "fw_retain_eval": {"status": "MEASURED", "bpb": retain},
            "probes_eval": {"status": "MEASURED", "bpb": probe},
            "probes_eval_shift": {"status": "MEASURED", "bpb": shift},
            "synth_fact_eval": {
                "status": "MEASURED",
                "fact_bpb": synth,
                "by_kind": {
                    "exact_span": {"fact_bpb": synth},
                    "generation": {"fact_bpb": synth + 1.0},
                },
                "by_domain": {
                    "T1": {"fact_bpb": synth + 2.0},
                    "T2": {"fact_bpb": synth + 3.0},
                    "T3": {"fact_bpb": synth + 4.0},
                },
            },
        }

    points = {
        "T0": point(5.0, 6.0, 7.0, retain=2.0, probe=3.0, shift=4.0, synth=10.0),
        "after_T1": point(3.0, 5.0, 7.0, retain=1.8, probe=2.9, shift=3.9, synth=9.0),
        "after_T2": point(3.5, 4.0, 6.0, retain=1.5, probe=2.7, shift=3.7, synth=8.0),
        "after_T3": point(3.7, 4.2, 5.0, retain=1.0, probe=2.5, shift=3.5, synth=7.0),
    }
    derived = cl_eval.compute_derived_metrics(points)
    assert derived["ACQUIRE"]["T1"] == pytest.approx(-2.0)
    assert derived["ACQUIRE"]["T2"] == pytest.approx(-2.0)
    assert derived["ACQUIRE"]["T3"] == pytest.approx(-2.0)
    assert derived["RETAIN"]["T1"] == pytest.approx(3.7 - 3.0)
    assert derived["RETAIN"]["T2"] == pytest.approx(4.2 - 4.0)
    assert derived["RETAIN"]["T3"] == pytest.approx(5.0 - 5.0)
    assert derived["BWT"] == pytest.approx((0.7 + 0.2 + 0.0) / 3.0)
    assert derived["NO_REGRESSION"]["fw_retain_eval"]["delta_bpb"] == pytest.approx(-1.0)
    assert derived["NO_REGRESSION"]["probes_eval"]["delta_bpb"] == pytest.approx(-0.5)
    assert derived["NO_REGRESSION"]["probes_eval_shift"]["delta_bpb"] == pytest.approx(-0.5)
    # Synthetic fact acquire/retain use the same stage grid.
    assert derived["synth"]["ACQUIRE"]["T1"] == pytest.approx(-1.0)
    assert derived["synth"]["ACQUIRE"]["T2"] == pytest.approx(-2.0)
    assert derived["synth"]["RETAIN"]["T1"] == pytest.approx(7.0 - 9.0)
    assert derived["synth"]["RETAIN"]["T2"] == pytest.approx(7.0 - 8.0)
    assert derived["synth"]["by_kind"]["generation"]["ACQUIRE"]["T1"] == pytest.approx(-1.0)
    # T3-domain synth bpb: T0=14, after_T1=13, after_T3=11 -> RETAIN_T1=-2.
    assert derived["synth"]["by_domain"]["T3"]["RETAIN"]["T1"] == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# upload guard / checkpoint metadata
# ---------------------------------------------------------------------------
class _FakeRemote:
    repo_id = cl_upload.BASE_REPO

    def __init__(self):
        self.uploads = []
        self.set_latest_calls = 0

    def upload(self, manifest, blob):
        self.uploads.append((manifest, Path(blob)))
        return f"rev-{len(self.uploads)}"

    def set_latest(self, manifest):  # pragma: no cover - must never be called
        self.set_latest_calls += 1
        raise AssertionError("Phase 4a upload must never call set_latest")


def _write_p4_checkpoint(path: Path, *, arm: str, seed: int, kind: str) -> Path:
    if kind == "adapter":
        params = {
            "lora.blocks.0.o_A": np.ones((16, 32), dtype=np.float32),
            "lora.blocks.0.o_B": np.full((32, 16), 0.01, dtype=np.float32),
        }
        optimizer = {
            "lora.blocks.0.o_A::m": np.zeros((16, 32), dtype=np.float32),
            "lora.blocks.0.o_A::v": np.zeros((16, 32), dtype=np.float32),
            "lora.blocks.0.o_B::m": np.zeros((32, 16), dtype=np.float32),
            "lora.blocks.0.o_B::v": np.zeros((32, 16), dtype=np.float32),
        }
        return cl_upload.save_phase4a_checkpoint(
            path,
            arm=arm,
            seed=seed,
            checkpoint_kind="adapter",
            params=params,
            optimizer=optimizer,
            rng=np.random.default_rng(0),
            stream_pos=10,
            step=2,
            base_checkpoint={
                "tag": cl_upload.BASE_TAG,
                "sha256": cl_upload.BASE_SHA256,
                "size_bytes": cl_upload.BASE_SIZE_BYTES,
                "repo": cl_upload.BASE_REPO,
            },
            lora_config={"rank": 16, "alpha": 32.0, "scale": 2.0, "targets": ["o"]},
            extra_state={},
        )
    return cl_upload.save_phase4a_checkpoint(
        path,
        arm=arm,
        seed=seed,
        checkpoint_kind="weights",
        params={
            "frontend.embedding.weight": np.ones((256, 4), dtype=np.float32),
            "blocks.0.p0": np.zeros((4, 4), dtype=np.float32),
        },
        optimizer={
            "frontend.embedding.weight::m": np.zeros((256, 4), dtype=np.float32),
            "blocks.0.p0::v": np.zeros((4, 4), dtype=np.float32),
        },
        rng=np.random.default_rng(1),
        stream_pos=20,
        step=3,
        base_checkpoint={
            "tag": cl_upload.BASE_TAG,
            "sha256": cl_upload.BASE_SHA256,
            "size_bytes": cl_upload.BASE_SIZE_BYTES,
            "repo": cl_upload.BASE_REPO,
        },
        extra_state={},
    )


def test_upload_guard_refusals_and_never_calls_set_latest(tmp_path):
    ckpt = _write_p4_checkpoint(tmp_path / "a1.npz", arm="A1", seed=0, kind="weights")
    meta = hub._checkpoint_meta(ckpt, strict=True)
    assert meta["format"] == hub.CHECKPOINT_FORMAT
    assert meta["version"] == hub.CHECKPOINT_VERSION
    assert meta["step"] == 3 and meta["stream_pos"] == 20
    assert "rng_state" in meta
    assert meta["extra_state"]["phase"] == "phase4a"
    assert meta["extra_state"]["checkpoint_kind"] == "weights"
    assert meta["extra_state"]["base_checkpoint"]["sha256"] == cl_upload.BASE_SHA256

    remote = _FakeRemote()
    hub_dir = tmp_path / "hub"
    result = cl_upload.guarded_upload(
        remote, ckpt, tag="phase4a-a1-s0", arm="A1", seed=0,
        kind="weights", hub_dir=hub_dir,
    )
    assert result["uploaded"] is True
    assert result["tag"] == "phase4a-a1-s0"
    assert result["set_latest_called"] is False
    assert len(remote.uploads) == 1
    assert remote.uploads[0][0].tag == "phase4a-a1-s0"
    assert remote.set_latest_calls == 0
    assert hub.verify(ckpt, remote.uploads[0][0])

    before = len(remote.uploads)
    for bad_tag, kwargs in [
        (cl_upload.BASE_TAG, {}),
        ("phase3-base-window-61035", {}),
        ("phase4a-a1-s0-never", {}),
        ("latest", {}),
        ("refs/latest.json", {}),
        ("phase4a-a2-s0", {}),
        ("phase4a-a1", {}),
        ("other-a1-s0", {}),
        ("phase4a-a1-s0", {"arm": "A1", "seed": 1}),
    ]:
        with pytest.raises(cl_upload.UploadGuardError):
            cl_upload.guarded_upload(
                remote, ckpt, tag=bad_tag, kind="weights", hub_dir=hub_dir, **kwargs
            )
    with pytest.raises(cl_upload.UploadGuardError):
        cl_upload.refuse_latest_ref("refs/latest.json")
    with pytest.raises(cl_upload.UploadGuardError):
        cl_upload.guarded_upload(
            remote, ckpt, tag="phase4a-a2-s0", hub_dir=hub_dir
        )  # checkpoint is arm A1
    assert len(remote.uploads) == before
    assert remote.set_latest_calls == 0


def test_a3_adapter_checkpoint_metadata_and_adapter_only_guard(tmp_path):
    adapter = _write_p4_checkpoint(
        tmp_path / "a3.npz", arm="A3", seed=0, kind="adapter"
    )
    payload = hub.load_checkpoint(adapter)
    assert sorted(payload.params) == [
        "lora.blocks.0.o_A", "lora.blocks.0.o_B"
    ]
    meta = hub._checkpoint_meta(adapter, strict=True)
    extra = meta["extra_state"]
    assert extra["checkpoint_kind"] == "adapter"
    assert extra["base_checkpoint"]["sha256"] == cl_upload.BASE_SHA256
    assert extra["lora"]["rank"] == 16
    remote = _FakeRemote()
    result = cl_upload.guarded_upload(
        remote, adapter, tag="phase4a-a3-s0", arm="A3", seed=0,
        kind="adapter", hub_dir=tmp_path / "hub",
    )
    assert result["uploaded"] is True
    assert remote.set_latest_calls == 0

    # An A3 adapter checkpoint may not smuggle base weights, and A1/A2 may not
    # be saved as adapter-only.
    with pytest.raises(cl_upload.UploadGuardError):
        cl_upload.save_phase4a_checkpoint(
            tmp_path / "bad_a3.npz",
            arm="A3", seed=0, checkpoint_kind="adapter",
            params={"blocks.0.o.weight": np.ones((2, 2))},
            optimizer={"blocks.0.o.weight::m": np.zeros((2, 2))},
            rng=np.random.default_rng(0), stream_pos=1, step=1,
            lora_config={"rank": 16},
        )
    with pytest.raises(cl_upload.UploadGuardError):
        cl_upload.save_phase4a_checkpoint(
            tmp_path / "bad_a1.npz",
            arm="A1", seed=0, checkpoint_kind="adapter",
            params={"lora.x": np.ones((2, 2))},
            optimizer={"lora.x::m": np.zeros((2, 2))},
            rng=np.random.default_rng(0), stream_pos=1, step=1,
            lora_config={"rank": 16},
        )


# ---------------------------------------------------------------------------
# retrieval injection / generation recall
# ---------------------------------------------------------------------------
class _CapEmbedder:
    encoder_version_hash = "fake:cap:v1"
    dim = 4

    def __init__(self, cap: int = 8):
        self.cap = int(cap)
        self.calls = 0

    def encode(self, text: str):
        self.calls += 1
        if len(text) > self.cap:
            raise EmbedderInputTooLong(f"too many wordpieces ({len(text)} > {self.cap})")
        vals = np.zeros(4, dtype=np.float32)
        vals[ord(text[0]) % 4 if text else 0] = 1.0
        return vals.tolist()


def test_retrieval_prefix_is_bounded_utf8_and_never_indexes_eval(fixture_corpus):
    corpus = cl_data.load_corpus(fixture_corpus)
    assert cl_retrieval.chunk_text("a" * 1000, max_chars=384)
    chunks = cl_retrieval.chunk_text("hello world " * 100, max_chars=50)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks).split() == ("hello world " * 100).split()

    # encode_safe shortens until the capped encoder accepts the text.
    capped = _CapEmbedder(cap=8)
    vec = cl_retrieval.encode_safe(capped, "one two three four five", cache={})
    assert vec.shape == (4,)
    assert capped.calls >= 2
    assert cl_retrieval.truncate_utf8("héllo", 2) == "h"

    embedder = HashingEmbedder()
    index = cl_retrieval.build_retrieval_index(
        corpus, stage_index=0, embedder=embedder,
    )
    expected_docs = len(corpus.tasks["T1"].train_docs) + len(corpus.synth_train_cards)
    assert len(index) == expected_docs
    assert set(index.doc_sources) == {"T1_train", "synth_train"}
    assert all(not doc_id.startswith(("T2", "T3")) for doc_id in index.doc_ids)
    # Eval bytes never enter the index.
    eval_blob = corpus.tasks["T1"].eval_docs[0]
    assert eval_blob not in corpus.tasks["T1"].train_bytes
    assert all(eval_blob.decode("utf-8", errors="replace") not in text
               for text in index.doc_texts)

    # Stage 2 includes current + prior task train docs and synth cards only.
    index2 = cl_retrieval.build_retrieval_index(
        corpus, stage_index=2, embedder=embedder,
    )
    assert set(index2.doc_sources) == {"T1_train", "T2_train", "T3_train", "synth_train"}
    assert len(index2) == (
        sum(len(corpus.tasks[t].train_docs) for t in cl_data.TASK_NAMES)
        + len(corpus.synth_train_cards)
    )

    hit = index2.prefix_for(corpus.tasks["T2"].train_docs[0])
    assert 0 < len(hit.prefix_bytes) <= cl_retrieval.MAX_PREFIX_BYTES == 512
    assert len(hit.doc_ids) <= cl_retrieval.TOP_K == 3
    hit.prefix_bytes.decode("utf-8")  # valid UTF-8 on the byte boundary
    assert index2.stats()["calls"] == 1
    assert index2.stats()["max_prefix_bytes"] == len(hit.prefix_bytes)
    assert all(s in ("T1_train", "T2_train", "T3_train", "synth_train")
               for s in hit.sources)
    # Scores are ordered non-increasing.
    assert list(hit.scores) == sorted(hit.scores, reverse=True)

    # A4 eval/index never includes held-out synth_fact_eval cards.
    for card in corpus.synth_eval_cards.values():
        assert card.text not in "\n".join(index.doc_texts)


@requires_torch
def test_a4_retrieval_prefix_injection_preserves_scored_alignment(fixture_corpus):
    corpus = cl_data.load_corpus(fixture_corpus)
    embedder = HashingEmbedder()
    index = cl_retrieval.build_retrieval_index(
        corpus, stage_index=0, embedder=embedder,
    )
    cfg = _tiny_cfg(seed=0)
    model = pretrain.ArmModel(cfg)
    model.eval()
    data = corpus.tasks["T1"].eval_docs[0][: 300]
    base = cl_eval.ArmLogprobs(model, block=8, device=torch.device("cpu"))
    augmented = cl_eval.ArmLogprobs(
        model, block=8, device=torch.device("cpu"), retrieval=index,
    )
    hit = index.prefix_for(data[:512], record=False)
    assert 0 < len(hit.prefix_bytes) <= 512
    expected = base.logprobs(hit.prefix_bytes + data)[len(hit.prefix_bytes):]
    got = augmented.logprobs(data)
    assert got.shape == (len(data), 256)
    assert np.allclose(got, expected, atol=1e-5)
    stats = index.stats()
    assert stats["calls"] == 1
    assert stats["max_prefix_bytes"] == len(hit.prefix_bytes)
    assert stats["recent_hits"][0]["prefix_bytes"] == len(hit.prefix_bytes)
    assert stats["recent_hits"][0]["hit_sources"]
    # The retrieval prefix actually changes the conditional log-probs.
    plain = base.logprobs(data)
    assert not np.allclose(got[1:], plain[1:], atol=1e-7)


@requires_torch
def test_generation_recall_uses_serving_decode_path_tiny_cpu():
    cfg = _tiny_cfg(seed=0)
    model = pretrain.ArmModel(cfg)
    model.eval()
    cases = [cl_eval.GenerationCase("c1", "exact_span", b"abc", b"d")]
    result = cl_eval.evaluate_generation_recall(model, cases, max_new_tokens=2)
    assert result["status"] == "MEASURED"
    assert result["n_cases"] == 1
    assert "serving_prefill" in result["serving_path"]
    row = result["cases"][0]
    assert row["case_id"] == "c1"
    assert isinstance(row["exact_match"], bool)
    assert len(row["generated"]) >= 1


# ---------------------------------------------------------------------------
# CLI dry-run / prereg / tiny smoke
# ---------------------------------------------------------------------------
def test_cli_dry_run_prereg_hash_is_deterministic_and_tiny_substrate(
    fixture_corpus, fixture_probes, capsys
):
    eval_dir, shift_dir = fixture_probes
    argv = [
        "--dry-run", "--json", "--arm", "A2", "--seed", "0", "--tiny-model",
        "--data-dir", str(fixture_corpus),
        "--eval-dir", str(eval_dir), "--eval-shift-dir", str(shift_dir),
    ]
    assert phase4.main(argv) == 0
    first = json.loads(capsys.readouterr().out)
    assert phase4.main(argv) == 0
    second = json.loads(capsys.readouterr().out)
    assert first["prereg_hash"] == second["prereg_hash"]
    assert first["prereg_hash"] == hash_payload(first["prereg"])
    assert first["resolved"]["tiny_model"] is True
    assert first["resolved"]["substrate"]["d_model"] == 32
    assert first["resolved"]["substrate"]["n_layers"] == 2
    assert first["resolved"]["steps_per_task"] == 600
    assert first["resolved"]["total_planned_steps"] == 1800
    payload = first["prereg"]
    assert payload["arms"]["A2"]["lr"] == 1e-4
    assert payload["arms"]["A2"]["replay_ratio"] == 0.25
    assert payload["arms"]["A3"]["lr"] == 3e-4
    assert payload["arms"]["A3"]["lora_rank"] == 16
    assert payload["arm_hyperparameters"]["reset_optimizer"] is True
    assert payload["schedule"]["eval_points"] == list(phase4.EVAL_POINTS)
    assert payload["data"]["manifest_sha256"] is not None
    assert payload["evaluation"]["ngram_baseline"]["sample_cap_bytes"] == 1_048_576
    # Pre-registration is sensitive to replay and arm choices.
    assert phase4.main(["--print-prereg-hash", "--arm", "A1", "--tiny-model",
                        "--data-dir", str(fixture_corpus),
                        "--eval-dir", str(eval_dir),
                        "--eval-shift-dir", str(shift_dir)]) == 0
    a1_hash_line = capsys.readouterr().out.strip()
    assert a1_hash_line.startswith("prereg_hash = ")
    assert first["prereg_hash"] not in a1_hash_line
    # Full (non-tiny) dry-run resolves the locked 8192-token effective batch.
    assert phase4.main(["--dry-run", "--json", "--arm", "A1",
                        "--data-dir", str(fixture_corpus),
                        "--eval-dir", str(eval_dir),
                        "--eval-shift-dir", str(shift_dir)]) == 0
    full = json.loads(capsys.readouterr().out)
    assert full["resolved"]["tiny_model"] is False
    assert full["resolved"]["substrate"]["d_model"] == 640
    assert full["resolved"]["effective_batch_tokens"] == 8192
    assert full["resolved"]["total_planned_steps"] == 1800


@requires_torch
def test_cli_tiny_smoke_runs_full_pipeline_in_seconds(
    fixture_corpus, fixture_probes, tmp_path, capsys
):
    eval_dir, shift_dir = fixture_probes
    run_dir = tmp_path / "run"
    out = tmp_path / "a1.json"
    argv = [
        "--arm", "A1", "--smoke-steps", "1", "--max-steps", "1",
        "--data-dir", str(fixture_corpus),
        "--eval-dir", str(eval_dir), "--eval-shift-dir", str(shift_dir),
        "--run-dir", str(run_dir), "--out", str(out),
    ]
    assert phase4.main(argv) == 0
    stdout = capsys.readouterr().out
    assert "COMPLETED" in stdout
    assert out.is_file()
    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["status"] == "COMPLETED"
    assert artifact["arm"] == "A1"
    assert artifact["provenance"]["corpus_manifest_sha256"] is not None
    assert artifact["provenance"]["substrate"]["config"]["d_model"] == 32
    assert artifact["provenance"]["mode"]["tiny_model"] is True
    assert artifact["prereg_hash"] == hash_payload(artifact["prereg"])
    assert artifact["training"]["optimizer"]["reset_optimizer"] is True
    assert artifact["training"]["optimizer"]["moments_zero"] is True
    assert artifact["training"]["phase3_optimizer_loaded"] is False
    assert artifact["training"]["skipped_steps"] == 0
    assert artifact["training"]["finite_checks"]["steps_checked"] == 1
    assert artifact["training"]["tok_per_s"] > 0
    assert set(artifact["eval"]) >= set(phase4.EVAL_POINTS)
    for stage in phase4.EVAL_POINTS:
        point = artifact["eval"][stage]
        assert "T1_eval" in point and "T2_eval" in point and "T3_eval" in point
        assert point["probes_eval"]["status"] == "MEASURED"
        assert point["probes_eval_shift"]["status"] == "MEASURED"
        assert point["fw_retain_eval"]["status"] == "MEASURED"
        assert point["synth_fact_eval"]["status"] == "MEASURED"
        assert point["T1_eval"]["bpb"] is not None
    derived = artifact["derived"]
    assert derived["ACQUIRE"]["T1"] is not None
    assert derived["RETAIN"]["T1"] == 0.0  # max-steps 1 copied after_T1 forward
    assert derived["NO_REGRESSION"]["probes_eval"]["delta_bpb"] is not None
    assert derived["synth"]["by_kind"]["exact_span"]["ACQUIRE"]["T1"] is not None

    assert len(artifact["checkpoints"]) == 1
    ckpt = artifact["checkpoints"][0]
    assert ckpt["tag"] == "phase4a-a1-s0"
    meta = hub._checkpoint_meta(ckpt["path"], strict=True)
    assert meta["extra_state"]["phase"] == "phase4a"
    assert meta["extra_state"]["arm"] == "A1"
    assert meta["extra_state"]["checkpoint_kind"] == "weights"
    assert Path(ckpt["path"]).is_file()
    assert hub.verify(Path(ckpt["path"]), hub.Manifest(
        tag=ckpt["tag"], sha256=ckpt["sha256"],
        size_bytes=Path(ckpt["path"]).stat().st_size,
    ))

    # Resume restores the checkpoint's eval/stage state without retraining.
    out2 = tmp_path / "a1_resume.json"
    resume_argv = list(argv)
    resume_argv[resume_argv.index("--out") + 1] = str(out2)
    resume_argv += ["--resume", ckpt["path"]]
    assert phase4.main(resume_argv) == 0
    resumed = json.loads(out2.read_text(encoding="utf-8"))
    assert resumed["status"] == "COMPLETED"
    assert resumed["training"]["global_step"] == 1
    assert len(resumed["checkpoints"]) == 1
    assert resumed["eval"]["T0"]["probes_eval"]["bpb"] == pytest.approx(
        artifact["eval"]["T0"]["probes_eval"]["bpb"]
    )
