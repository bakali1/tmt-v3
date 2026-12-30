"""Focused contracts loaded from the AST runner's isolated mutated source tree."""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
MUTANT_ROOT = Path(
    os.environ.get("TMT3_MUTANT_ROOT", os.environ.get("PYTHONPATH", "").split(os.pathsep)[0])
)
if not (MUTANT_ROOT / "tmt3").is_dir():
    MUTANT_ROOT = ROOT / "src"
for path in (str(MUTANT_ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)


def _load(relpath: str, name: str):
    path = MUTANT_ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_router_topk_capacity_and_aux_contracts():
    router = _load("tmt3/moe/router.py", "_mutated_router")
    probs = torch.tensor([[0.1, 0.6, 0.3], [0.8, 0.1, 0.1]])
    idx, weights = router.topk_deterministic(probs, 2)
    assert idx.tolist() == [[1, 2], [0, 1]]
    assert torch.allclose(weights.sum(-1), torch.ones(2))
    tied, _ = router.topk_deterministic(torch.full((1, 4), 0.25), 3)
    assert tied.tolist() == [[0, 1, 2]]
    top_idx = torch.tensor([[0], [0], [1], [1]])
    top_weights = torch.ones((4, 1))
    masked, dropped, capacity = router.capacity_mask(
        torch.ones((4, 2)) / 2, top_idx, top_weights, 0.5
    )
    assert capacity == 1 and masked[:, 0].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert float(dropped) == 0.5
    assert router.switch_aux_loss(probs, idx[:, :1], 0.0) is None
    assert float(router.switch_aux_loss(probs, idx[:, :1], 0.1)) > 0
    with pytest.raises(ValueError):
        router.RouterConfig(n_experts=True)
    with pytest.raises(ValueError):
        router.RouterConfig(top_k=True)


def test_package_digest_metadata_contracts():
    package = _load("tmt3/moe/package.py", "_mutated_package")
    state = {"w": np.array([1.0, 2.0], dtype=np.float32)}
    digest = package.weights_sha256(state)
    assert len(digest) == 64
    assert digest == package.weights_sha256(dict(reversed(list(state.items()))))
    changed = {"w": np.array([1.0, 3.0], dtype=np.float32)}
    assert digest != package.weights_sha256(changed)
    meta = package.ExpertPackageMeta(0, None, None, "T1", (), digest)
    assert package.ExpertPackageMeta.from_dict(meta.to_dict()) == meta
    with pytest.raises(package.PackageError):
        package.ExpertPackageMeta(-1, None, None, "T1", (), digest)
    contract = package.k8_package_contract(n_experts=5, reserved_replay_slot=0)
    assert contract["n_experts"] == 5 and contract["reserved_replay_slot"] == 0
    for count in (4, 9):
        with pytest.raises(package.PackageError):
            package.k8_package_contract(n_experts=count, reserved_replay_slot=0)
    with pytest.raises(package.PackageError):
        package.k8_package_contract(n_experts=5, reserved_replay_slot=5)
    with pytest.raises(package.PackageError):
        package.router_sha256({"adapter.weight": np.ones(1, dtype=np.float32)})


def test_ce_ruler_boundaries_and_aggregation():
    ce = _load("tmt3/eval/ce_ruler.py", "tmt3.eval.ce_ruler")
    assert ce.min_disjoint_bytes(16, 20000) == 16 * 20001 + 20000
    assert ce.validate_ruler_config(16, 3) == (3, 16)
    for count in (15, 33):
        with pytest.raises(ValueError):
            ce.validate_ruler_config(count, 3)
    mean, se = ce._mean_se([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0) and se > 0
    table = ce.TableByteModel(
        contexts=np.array([0], dtype=np.uint64),
        table=np.zeros((1, ce.VOCAB), dtype=np.float64),
    )
    assert table.logprobs(b"").shape == (0, ce.VOCAB)
    assert table.logprobs(b"a").shape == (1, ce.VOCAB)


def test_ce_ruler_ngram_cache_exact_limit_and_accounting(monkeypatch):
    ce = _load("tmt3/eval/ce_ruler.py", "tmt3.eval._mutated_ce_ruler_cache")
    monkeypatch.setattr(ce, "order8_nll", lambda data, train=None: float(len(data)))
    ce._clear_ngram_cache()
    monkeypatch.setattr(ce, "_NGRAM_CACHE_LIMIT_BYTES", 16)
    ce._cached_ngram_nll(b"1234567890123456", None)
    assert len(ce._NGRAM_CACHE) == 1 and ce._NGRAM_CACHE_BYTES == 16
    ce._clear_ngram_cache()
    ce._cached_ngram_nll(b"12345", None)
    ce._cached_ngram_nll(b"12345678901", None)
    assert len(ce._NGRAM_CACHE) == 2
    assert ce._NGRAM_CACHE_BYTES == 16

    ce._clear_ngram_cache()
    monkeypatch.setattr(ce, "_NGRAM_CACHE_LIMIT_BYTES", 10)
    ce._cached_ngram_nll(b"123456", None)
    ce._cached_ngram_nll(b"12345", None)
    assert len(ce._NGRAM_CACHE) == 1
    assert ce._NGRAM_CACHE_BYTES == 5
    ce._clear_ngram_cache()


def test_t0_cache_integrity_and_completion_contracts(tmp_path):
    cache = _load("tmt3/cl/t0_cache.py", "_mutated_t0_cache")
    path = tmp_path / "entry.bin"
    key = cache.Key("a", 100, "disjoint", 64, "code")
    cache.publish(path, key, "guard", {"value": 1})
    assert cache.read(path, key, "guard") == {"value": 1}
    assert cache.read(path, key._replace(prefix_len=128), "guard") is None
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    assert cache.read(path, key, "guard") is None
    required = {"T1_eval", "T2_eval", "T3_eval", "fw_retain_eval",
                "probes_eval", "probes_eval_shift", "synth_fact_eval"}
    point = {name: {"status": "MEASURED"} for name in required}
    assert cache._complete(point)
    point.pop("T1_eval")
    assert not cache._complete(point)


def test_t0_cache_fingerprint_and_sdpa_getter_contract(tmp_path):
    cache = _load("tmt3/cl/t0_cache.py", "_mutated_t0_cache_fingerprint")
    with pytest.raises(ValueError):
        cache._encode(float("nan"))

    cuda = SimpleNamespace(
        flash_sdp_enabled=lambda: True,
        math_sdp_enabled=lambda: True,
        mem_efficient_sdp_enabled=lambda: True,
        cudnn_sdp_enabled=lambda: True,
        fp16_bf16_reduction_math_sdp_allowed=lambda: True,
    )
    fake_torch = SimpleNamespace(
        backends=SimpleNamespace(cuda=cuda),
        _C=SimpleNamespace(_get_overrideable_sdp_enabled=lambda: True),
    )
    assert cache._sdpa_settings(fake_torch)["overrideable"] is True

    cfg = SimpleNamespace(
        eval_dir_path=tmp_path / "eval", eval_shift_dir_path=tmp_path / "shift",
        max_eval_bytes=100, arm="a", seq_len=8, generation_recall=False,
        repetition_penalty=1.0, precision="fp32", compile=False,
    )
    @dataclass
    class _Config:
        marker: int = 1

    def _model_buffers(moe_val: float, layer_val: float):
        return [
            ("moe.hidden", torch.tensor([moe_val], dtype=torch.float32)),
            ("layer.scale", torch.tensor([layer_val], dtype=torch.float32)),
        ]

    stack = SimpleNamespace(
        config=_Config(), router=SimpleNamespace(config=_Config()),
        named_parameters=lambda: [],
        named_buffers=lambda: [
            ("moe.stack.hidden", torch.tensor([1.0], dtype=torch.float32))
        ],
    )
    model = SimpleNamespace(
        training=False, named_parameters=lambda: [],
        named_buffers=lambda: _model_buffers(1.0, 1.0),
    )
    corpus = SimpleNamespace(
        task_eval_bytes=lambda task: task.encode(), fw_retain_bytes=b"retain",
        synth_eval_file_bytes=b"synth", synth_eval_cards={}, synth_eval_queries=[],
    )
    common = dict(
        torch=SimpleNamespace(__version__="test", __config__=SimpleNamespace(show=lambda: ""),
                              backends=SimpleNamespace(cpu=SimpleNamespace(get_cpu_capability=lambda: ""),
                                                       cuda=cuda),
                              _C=SimpleNamespace(_get_overrideable_sdp_enabled=lambda: True),
                              get_num_threads=lambda: 1, get_float32_matmul_precision=lambda: "highest",
                              are_deterministic_algorithms_enabled=lambda: False),
        model=model, stack=stack, device=SimpleNamespace(type="cpu"), cfg=cfg,
        corpus=corpus, train=b"train", ngram=b"ngram", load_probes=lambda *args: {},
        ruler_version="v", n_slices=3, substrate="s", arm="a", anchor_sha="anchor",
    )
    first = cache.fingerprint(**common)
    # Excluded model-level MoE buffers do not invalidate the fingerprint.
    model.named_buffers = lambda: _model_buffers(2.0, 1.0)
    assert cache.fingerprint(**common) == first
    # Positive control: a non-MoE model buffer is included and verified.
    model.named_buffers = lambda: _model_buffers(1.0, 2.0)
    assert cache.fingerprint(**common) != first
    # Positive control: stack MoE buffers are included even with moe.* names.
    model.named_buffers = lambda: _model_buffers(1.0, 1.0)
    stack.named_buffers = lambda: [
        ("moe.stack.hidden", torch.tensor([2.0], dtype=torch.float32))
    ]
    assert cache.fingerprint(**common) != first
