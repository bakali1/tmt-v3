"""Hypothesis property-based fuzz tests for train/pretrain.py, cl/lora.py,
eval/cl_ruler.py, eval/retrieval.py and data/contamination.py.

CPU-only, tiny shapes, `max_examples=25, deadline=None`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from tmt3.train import pretrain as pretrain_mod  # noqa: E402
from tmt3.cl import lora as lora_mod  # noqa: E402
from tmt3.eval import cl_ruler as cl_ruler_mod  # noqa: E402
from tmt3.eval import retrieval as retrieval_mod  # noqa: E402
from tmt3.data import contamination as contam_mod  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _pretrain_cfg(**overrides):
    base = dict(
        arm="window",
        d_model=64,
        n_layers=2,
        d_ff=32,
        window=8,
        chunk=4,
        seq_len=16,
        batch_size=2,
        lr=1e-3,
        wd=0.1,
        steps=4,
        seed=0,
        precision="fp32",
        sync=False,
        out_dir="runs/pretrain",
        resume=False,
        resume_from=None,
        extras={},
    )
    base.update(overrides)
    return pretrain_mod.PretrainConfig(**base)


def _identity_index(n, dim=None):
    dim = max(dim if dim is not None else n, n)
    vecs = np.eye(n, dim)
    slots = [retrieval_mod.Slot(f"s{i}", vecs[i], f"doc {i}") for i in range(n)]
    return retrieval_mod.SlotIndex(slots)


# ---------------------------------------------------------------------------
# train/pretrain.py
# ---------------------------------------------------------------------------
@settings(max_examples=25, deadline=None)
@given(
    dtype=st.sampled_from(
        ["float32", "float16", "bfloat16", "fp32", "fp16-amp", "int8", "nope"]
    ),
)
def test_parity_tolerance_dtype_rules(dtype):
    tol = pretrain_mod.parity_tolerance(dtype)
    if dtype in ("float32", "fp32", "int8", "nope"):
        assert tol == pretrain_mod.PARITY_TOL
    else:
        assert tol == pretrain_mod.PARITY_TOL_HALF


@settings(max_examples=25, deadline=None)
@given(value=st.floats(min_value=0.0, max_value=1.0), tol=st.floats(min_value=0.0, max_value=1.0))
def test_parity_entry_pass_rule(value, tol):
    entry = pretrain_mod._parity_entry("kind", value=value, tol=tol)
    assert entry["gated"] is True
    assert entry["pass"] is (value <= tol)
    assert float(entry) == value


@settings(max_examples=25, deadline=None)
@given(value=st.floats(min_value=0.0, max_value=1.0))
def test_parity_entry_priced_has_no_tol(value):
    entry = pretrain_mod._parity_entry("kind", value=value, gated=False)
    assert entry["gated"] is False
    assert "tol" not in entry
    assert entry["pass"] is None
    assert entry["value"] == value


def test_parity_entry_without_value():
    entry = pretrain_mod._parity_entry("kind")
    assert entry == {"kind": "kind", "pass": None, "reason": "not measured"}


def test_strict_json_non_finite_marker():
    out = pretrain_mod._strict_json(
        {"a": float("nan"), "b": [float("inf")], "c": 1.0, "d": np.float64(2.5)}
    )
    assert out["a"].startswith("non-finite(")
    assert out["b"][0].startswith("non-finite(")
    assert out["c"] == 1.0
    assert out["d"] == 2.5


@settings(max_examples=25, deadline=None)
@given(arm=st.sampled_from(pretrain_mod.BAKEOFF_ARMS), n=st.integers(min_value=1, max_value=5))
def test_layer_kinds_arm_patterns(arm, n):
    kinds = pretrain_mod._layer_kinds(arm, n)
    if arm == "window":
        assert kinds == ["window"] * n
    elif arm == "tmt0":
        assert kinds == ["tmt0"] * n
    else:
        assert kinds == [pretrain_mod.HYBRID_PATTERN[i % len(pretrain_mod.HYBRID_PATTERN)] for i in range(n)]


def test_layer_kinds_rejects_bad_arm_and_n_layers():
    with pytest.raises(ValueError):
        pretrain_mod._layer_kinds("bogus", 2)
    with pytest.raises(ValueError):
        pretrain_mod._layer_kinds("window", 0)


@settings(max_examples=1, deadline=None)
@given(bad=st.sampled_from([
    {"arm": "bogus"},
    {"vocab": "nope"},
    {"precision": "nope"},
    {"extras": {"delta_kernel": "nope"}},
    {"d_model": 0},
    {"n_layers": 0},
    {"d_ff": 0},
    {"window": 0},
    {"chunk": 0},
    {"seq_len": 1},
    {"batch_size": 0},
    {"steps": 0},
    {"lr": 0.0},
    {"lr": -1.0},
]))
def test_validate_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        pretrain_mod._validate_config(_pretrain_cfg(**bad))


@settings(max_examples=25, deadline=None)
@given(arm=st.sampled_from(pretrain_mod.BAKEOFF_ARMS), precision=st.sampled_from(["fp32", "fp16-amp"]), kernel=st.sampled_from(["reference", "fla"]))
def test_validate_config_accepts_known_values(arm, precision, kernel):
    pretrain_mod._validate_config(_pretrain_cfg(arm=arm, precision=precision, extras={"delta_kernel": kernel}))


@settings(max_examples=25, deadline=None)
@given(seq_len=st.integers(min_value=1, max_value=8), n_ids=st.integers(min_value=1, max_value=12))
def test_packed_windows_shape_and_dtype(seq_len, n_ids):
    ids = (np.arange(n_ids, dtype=np.uint64) % 256).astype(np.uint8)
    windows = pretrain_mod._packed_windows(ids, seq_len)
    need = seq_len + 1
    assert windows.ndim == 2
    assert windows.shape[1] == need
    assert windows.dtype == np.uint8
    if n_ids >= 2 * need:
        flat = windows.reshape(-1)
        assert flat.size == int(windows.shape[0]) * need
        assert np.array_equal(flat, ids[: flat.size])


@settings(max_examples=25, deadline=None)
@given(n_windows=st.integers(min_value=1, max_value=6), val_fraction=st.floats(min_value=0.0, max_value=0.9))
def test_split_windows_train_never_empty(n_windows, val_fraction):
    seq_len = 4
    inputs = np.zeros((n_windows, seq_len), dtype=np.int64)
    targets = np.zeros((n_windows, seq_len - 1), dtype=np.int64)
    train_x, train_y, val_x, val_y = pretrain_mod._split_windows(inputs, targets, val_fraction)
    assert train_x.shape[0] >= 1
    if n_windows > 1:
        assert train_x.shape[0] + val_x.shape[0] == n_windows
        assert val_x.shape[0] >= 1
        assert np.array_equal(val_x, inputs[-val_x.shape[0]:])
    else:
        assert val_x.shape[0] == 1


@settings(max_examples=25, deadline=None)
@given(n_train=st.integers(min_value=1, max_value=10), batch_size=st.integers(min_value=1, max_value=8))
def test_next_batch_indices_bounds(n_train, batch_size):
    rng = np.random.default_rng(7)
    order: list[int] = []
    for _ in range(4):
        idx = pretrain_mod._next_batch_indices(order, rng, n_train, batch_size)
        assert len(idx) >= 1
        assert len(idx) <= min(batch_size, n_train)
        assert all(0 <= i < n_train for i in idx)


def test_next_batch_indices_no_repeat_within_epoch():
    rng = np.random.default_rng(7)
    order: list[int] = []
    taken: list[int] = []
    for _ in range(2):
        idx = pretrain_mod._next_batch_indices(order, rng, 20, 4)
        taken.extend(idx)
    assert len(taken) == 8
    assert len(set(taken)) == 8


def test_next_batch_indices_requires_training_windows():
    with pytest.raises(ValueError):
        pretrain_mod._next_batch_indices([], np.random.default_rng(0), 0, 1)


@settings(max_examples=25, deadline=None)
@given(a=st.sampled_from([b"x", "y"]), chunks=st.lists(st.one_of(st.binary(), st.text(max_size=3))))
def test_as_bytes_forms(a, chunks):
    if isinstance(a, bytes):
        assert pretrain_mod._as_bytes(a) == a
    else:
        assert pretrain_mod._as_bytes(a) == a.encode("utf-8")
    assert pretrain_mod._as_bytes(chunks) == b"".join(
        c if isinstance(c, bytes) else c.encode("utf-8") for c in chunks
    )


def test_encode_ids_byte_frontend_is_identity():
    class _ByteFrontend:
        kind = "byte"
    out = pretrain_mod._encode_ids(_ByteFrontend(), b"abc")
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, np.frombuffer(b"abc", dtype=np.uint8))


@settings(max_examples=25, deadline=None)
@given(n_train=st.integers(min_value=8, max_value=20), batch_size=st.integers(min_value=1, max_value=4))
def test_grad_accum_micro_batches_within_epoch(n_train, batch_size):
    rng = np.random.default_rng(0)
    order: list[int] = []
    taken: list[int] = []
    for _ in range(2):
        idx = pretrain_mod._next_batch_indices(order, rng, n_train, batch_size)
        taken.extend(idx)
    assert len(taken) <= n_train
    assert len(set(taken)) == len(taken)


def test_pretrain_config_defaults():
    cfg = pretrain_mod.PretrainConfig()
    assert cfg.arm == "window"
    assert cfg.extras == {}


# ---------------------------------------------------------------------------
# cl/lora.py
# ---------------------------------------------------------------------------
def test_lora_config_defaults_and_scale():
    cfg = lora_mod.LoRAConfig()
    assert cfg.rank == 16
    assert cfg.alpha == 32.0
    assert cfg.scale == 2.0
    assert cfg.targets == lora_mod.LORA_TARGETS


@settings(max_examples=25, deadline=None)
@given(rank=st.sampled_from([0, -1, True, 2.5, "4"]), alpha=st.sampled_from([0.0, -1.0]), targets=st.sampled_from([(), ("nope",), ("o", "nope")]))
def test_lora_config_rejects_invalid(rank, alpha, targets):
    with pytest.raises(ValueError):
        lora_mod.LoRAConfig(rank=rank, alpha=alpha, targets=targets)


def test_lora_config_target_subset_is_valid():
    cfg = lora_mod.LoRAConfig(rank=4, alpha=4.0, targets=("o",))
    assert cfg.scale == 1.0


def test_lora_shapes_table():
    shapes = lora_mod._shapes(d_model=8, d_ff=16, rank=4)
    assert set(shapes) == {f"{t}_{p}" for t in lora_mod.LORA_TARGETS for p in ("A", "B")}
    assert shapes["qkv_q_A"] == (4, 8)
    assert shapes["qkv_q_B"] == (8, 4)
    assert shapes["gate_A"] == (4, 8)
    assert shapes["gate_B"] == (16, 4)
    assert shapes["down_A"] == (4, 16)
    assert shapes["down_B"] == (8, 4)


def test_block_lora_target_subset():
    torch = pytest.importorskip("torch")
    block = lora_mod._BlockLoRA(d_model=8, d_ff=16, rank=4, targets=("o",))
    names = [n for n, _ in block.named_parameters()]
    assert names == ["o_A", "o_B"]


def test_block_lora_zero_init():
    torch = pytest.importorskip("torch")
    targets = lora_mod.LORA_TARGETS
    block = lora_mod._BlockLoRA(d_model=8, d_ff=16, rank=4, targets=targets)
    names = [n for n, _ in block.named_parameters()]
    for t in targets:
        assert f"{t}_A" in names and f"{t}_B" in names
    for name, param in block.named_parameters():
        if name.endswith("_B"):
            assert torch.all(param == 0)
        else:
            fan_in = int(param.shape[1])
            bound = 1.0 / math.sqrt(fan_in)
            assert float(param.min()) >= -bound
            assert float(param.max()) <= bound


def test_block_lora_delta_is_exact_zero_with_zero_b():
    torch = pytest.importorskip("torch")
    block = lora_mod._BlockLoRA(d_model=8, d_ff=16, rank=4, targets=lora_mod.LORA_TARGETS)
    x = torch.randn(3, 8)
    with torch.no_grad():
        delta = torch.nn.functional.linear(torch.nn.functional.linear(x, block.o_A), block.o_B)
    assert torch.equal(delta, torch.zeros_like(delta))


def test_block_lora_delta_shape_finiteness_and_formula():
    torch = pytest.importorskip("torch")
    block = lora_mod._BlockLoRA(d_model=8, d_ff=16, rank=4, targets=lora_mod.LORA_TARGETS)
    with torch.no_grad():
        for _, param in block.named_parameters():
            param.copy_(torch.randn(param.shape) * 0.1)
    x = torch.randn(2, 8)
    scale = lora_mod.LoRAConfig(rank=4, alpha=8.0).scale
    delta = torch.nn.functional.linear(torch.nn.functional.linear(x, block.o_A), block.o_B) * scale
    manual = (x @ block.o_A.T) @ block.o_B.T * scale
    assert delta.shape == (2, 8)
    assert bool(torch.isfinite(delta).all())
    assert torch.allclose(delta, manual)


def test_lora_scaling_linearity():
    torch = pytest.importorskip("torch")
    block1 = lora_mod._BlockLoRA(d_model=8, d_ff=16, rank=4, targets=lora_mod.LORA_TARGETS)
    block2 = lora_mod._BlockLoRA(d_model=8, d_ff=16, rank=4, targets=lora_mod.LORA_TARGETS)
    with torch.no_grad():
        block1.o_A.copy_(torch.randn_like(block1.o_A))
        block1.o_B.copy_(torch.randn_like(block1.o_B))
        block2.o_A.copy_(block1.o_A)
        block2.o_B.copy_(block1.o_B)
    x = torch.randn(2, 8)
    base = torch.nn.functional.linear(torch.nn.functional.linear(x, block1.o_A), block1.o_B)
    s1 = lora_mod.LoRAConfig(rank=4, alpha=4.0).scale
    s2 = lora_mod.LoRAConfig(rank=4, alpha=8.0).scale
    d1 = base * s1
    d2 = base * s2
    assert torch.allclose(d2, 2.0 * d1)


def test_lora_adapters_export_and_hotswap():
    torch = pytest.importorskip("torch")
    d_model, d_ff, n_blocks, rank = 8, 16, 2, 4

    class _LMHead:
        def __init__(self):
            self.weight = torch.zeros(32, d_model)

    class _MLP:
        def __init__(self):
            self.gate = SimpleNamespace(weight=torch.zeros(d_ff, d_model))

    class _Model:
        def __init__(self):
            self.frontend = SimpleNamespace(embedding=_LMHead())
            self.mlps = [_MLP() for _ in range(n_blocks)]
            self.blocks = [None] * n_blocks

    model = _Model()
    cfg = lora_mod.LoRAConfig(rank=rank, alpha=2.0 * rank)
    adapters = lora_mod.LoRAAdapters(model, cfg)
    names = adapters.parameter_names()
    assert len(names) == n_blocks * 7 * 2
    state = adapters.export_adapter_state()
    assert set(state) == set(names)
    param_map = dict(adapters.named_parameters())
    for name in names:
        assert state[name].shape == param_map[name].shape
    for name in names:
        if name.endswith("_B"):
            assert torch.all(state[name] == 0)
    mutated = {
        "lora." + name: (t + 1.0 if name.endswith("_B") else t.clone())
        for name, t in state.items()
    }
    params_before = dict(adapters.named_parameters())
    adapters.hotswap_(mutated)
    expected = {name: mutated["lora." + name] for name in names}
    for name, param in adapters.named_parameters():
        assert param is params_before[name]
        assert torch.allclose(param, expected[name])
    bad = dict(mutated)
    bad["lora.blocks.0.o_B"] = torch.zeros(3)
    with pytest.raises(ValueError):
        adapters.hotswap_(bad)
    with pytest.raises(ValueError):
        adapters.hotswap_({"blocks.0.o_A": torch.zeros(1)})


def test_lora_adapters_target_subset():
    torch = pytest.importorskip("torch")
    d_model, d_ff, n_blocks, rank = 8, 16, 2, 4

    class _LMHead:
        def __init__(self):
            self.weight = torch.zeros(32, d_model)

    class _MLP:
        def __init__(self):
            self.gate = SimpleNamespace(weight=torch.zeros(d_ff, d_model))

    class _Model:
        def __init__(self):
            self.frontend = SimpleNamespace(embedding=_LMHead())
            self.mlps = [_MLP() for _ in range(n_blocks)]
            self.blocks = [None] * n_blocks

    model = _Model()
    adapters = lora_mod.LoRAAdapters(
        model, lora_mod.LoRAConfig(rank=rank, alpha=2.0 * rank, targets=("o",))
    )
    assert adapters.parameter_names() == [
        "blocks.0.o_A", "blocks.0.o_B", "blocks.1.o_A", "blocks.1.o_B"
    ]


# ---------------------------------------------------------------------------
# eval/cl_ruler.py
# ---------------------------------------------------------------------------
def _results_equal(a, b) -> bool:
    """NaN-safe structural equality (UNMEASURED is NaN, never 0)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_results_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_results_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return a == b

def _const_arm():
    class _ConstArm:
        def encode(self, sequences):
            return np.zeros((len(sequences), 1), dtype=np.float64)

        def recall(self, states):
            return np.zeros((len(states), cl_ruler_mod.PAYLOAD_LEN), dtype=np.int64)
    return _ConstArm()


@settings(max_examples=25, deadline=None)
@given(v=st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True), st.text(max_size=4)))
def test_is_measured_matches_float_semantics(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        expected = False
    else:
        expected = not math.isnan(f)
    assert cl_ruler_mod.is_measured(v) is expected


def test_is_measured_known_values():
    assert cl_ruler_mod.is_measured(None) is False
    assert cl_ruler_mod.is_measured(float("nan")) is False
    assert cl_ruler_mod.is_measured(0.0) is True
    assert cl_ruler_mod.is_measured(1) is True
    assert cl_ruler_mod.is_measured("abc") is False


@settings(max_examples=25, deadline=None)
@given(k=st.sampled_from([2, 4, 8, 16, 32, 64, 128, 256]))
def test_alphabet_symbols_valid(k):
    alpha = cl_ruler_mod.alphabet_symbols(k)
    assert alpha is not None
    assert len(alpha) == k
    assert cl_ruler_mod.alphabet_symbols(None) is None
    assert cl_ruler_mod.alphabet_symbols("full") is None


def test_alphabet_symbols_invalid():
    for bad in (0, 1, 3, 5, 100):
        with pytest.raises(ValueError):
            cl_ruler_mod.alphabet_symbols(bad)


@settings(max_examples=25, deadline=None)
@given(se=st.floats(min_value=0.0, max_value=10.0))
def test_no_regression_bound(se):
    t = cl_ruler_mod.CLThresholds()
    assert t.no_regression_bound(se) == max(t.max_delta_nats_per_byte, t.pilot_se_multiplier * se)


@settings(max_examples=25, deadline=None)
@given(
    delta=st.one_of(st.none(), st.floats(min_value=-1.0, max_value=1.0)),
    se=st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)),
)
def test_no_regression_verdict(delta, se):
    out = cl_ruler_mod.no_regression_verdict(delta, se)
    if delta is None:
        assert out["status"] == "UNMEASURED"
        return
    if se is None:
        if delta <= cl_ruler_mod.DEFAULT_THRESHOLDS.max_delta_nats_per_byte:
            assert out["status"] == "PASS"
        else:
            assert out["status"] == "UNMEASURED"
        return
    bound = max(cl_ruler_mod.DEFAULT_THRESHOLDS.max_delta_nats_per_byte,
                  cl_ruler_mod.DEFAULT_THRESHOLDS.pilot_se_multiplier * se)
    passed = delta <= bound
    flagged = delta > cl_ruler_mod.DEFAULT_THRESHOLDS.max_delta_nats_per_byte and \
        delta > cl_ruler_mod.DEFAULT_THRESHOLDS.pilot_se_multiplier * se
    assert out["status"] == ("PASS" if passed else "FAIL")
    assert out["flagged"] is flagged
    assert out["bound"] == bound


def test_fact_stream_validation():
    keys = np.zeros((2, 2, cl_ruler_mod.KEY_LEN), dtype=np.uint8)
    pays = np.zeros((2, 2, cl_ruler_mod.PAYLOAD_LEN), dtype=np.uint8)
    with pytest.raises(ValueError):
        cl_ruler_mod.FactStream(keys=np.zeros(4, dtype=np.uint8), payloads=pays)
    with pytest.raises(ValueError):
        cl_ruler_mod.FactStream(keys=np.zeros((2, 2, 5), dtype=np.uint8), payloads=pays)
    with pytest.raises(ValueError):
        cl_ruler_mod.FactStream(keys=np.zeros((2, 1, cl_ruler_mod.KEY_LEN), dtype=np.uint8),
                                payloads=np.zeros((2, 1, cl_ruler_mod.PAYLOAD_LEN), dtype=np.uint8))
    with pytest.raises(ValueError):
        cl_ruler_mod.FactStream(keys=keys, payloads=np.zeros((2, 3, cl_ruler_mod.PAYLOAD_LEN), dtype=np.uint8))


@settings(max_examples=25, deadline=None)
@given(n_facts=st.integers(min_value=2, max_value=5), n=st.integers(min_value=1, max_value=6))
def test_gen_fact_stream_shapes(n_facts, n):
    rng = np.random.default_rng(0)
    stream = cl_ruler_mod.gen_fact_stream(n_facts, n, rng)
    assert stream.n == n
    assert stream.n_facts == n_facts
    assert stream.keys.shape == (n, n_facts, cl_ruler_mod.KEY_LEN)
    with pytest.raises(ValueError):
        cl_ruler_mod.gen_fact_stream(1, n, rng)


@settings(max_examples=25, deadline=None)
@given(n_facts=st.integers(min_value=2, max_value=4), gap=st.integers(min_value=0, max_value=6))
def test_build_sequences_length_and_cue(n_facts, gap):
    rng = np.random.default_rng(1)
    keys = rng.integers(0, 256, size=(3, n_facts, cl_ruler_mod.KEY_LEN)).astype(np.uint8)
    pays = rng.integers(0, 4, size=(3, n_facts, cl_ruler_mod.PAYLOAD_LEN)).astype(np.uint8)
    stream = cl_ruler_mod.FactStream(keys=keys, payloads=pays)
    length = cl_ruler_mod.FACT_LEN * n_facts + gap + cl_ruler_mod.KEY_LEN
    for kind in ("stream", "stream_nuis1", "stream_nuis2"):
        seq = cl_ruler_mod.build_sequences(kind, stream, gap, rng, None)
        assert seq.shape == (3, length)
        assert seq.dtype == np.uint8
    seq = cl_ruler_mod.build_sequences("stream", stream, gap, rng, None)
    np.testing.assert_array_equal(seq[:, -cl_ruler_mod.KEY_LEN:], keys[:, -1])


@settings(max_examples=25, deadline=None)
@given(n=st.integers(min_value=8, max_value=16), k=st.integers(min_value=1, max_value=4))
def test_make_cell_bounds(n, k):
    rng = np.random.default_rng(3)
    P = rng.integers(0, 4, size=(n, k))
    Y = rng.integers(0, 4, size=(n, k))
    cell = cl_ruler_mod.make_cell("c", P, Y, 0, 4)
    assert 0.0 <= cell["per_byte"] <= 1.0
    assert 0.0 <= cell["exact4"] <= 1.0
    assert cell["verdict"] in ("SIGNAL", "NULL", "UNPOWERED")
    cell2 = cl_ruler_mod.make_cell("c", P, Y, 0, 4)
    assert cell2 == cell


@settings(max_examples=25, deadline=None)
@given(n=st.integers(min_value=8, max_value=16), k=st.integers(min_value=1, max_value=3))
def test_coverage_report_bounds(n, k):
    rng = np.random.default_rng(5)
    y = rng.integers(0, 3, size=(n, k))
    tr, te = cl_ruler_mod._split(n, 0)
    cov = cl_ruler_mod.coverage_report(y, tr, te, 4)
    assert 0.0 <= cov["coverage"] <= 1.0
    assert len(cov["coverage_pos"]) == k


def test_cell_verdict_boundaries():
    cov_ok = {"coverage": 1.0, "train_distinct_frac": 1.0}
    assert cl_ruler_mod.cell_verdict({"per_byte": None}, cov_ok) == "UNPOWERED"
    assert cl_ruler_mod.cell_verdict(
        {"per_byte": 0.5, "null_per_byte": 0.0, "se_per_byte": 0.1}, cov_ok
    ) == "SIGNAL"
    assert cl_ruler_mod.cell_verdict(
        {"per_byte": 0.1, "null_per_byte": 0.5, "se_per_byte": 0.0}, cov_ok
    ) == "NULL"
    cov_low = {"coverage": 0.5, "train_distinct_frac": 1.0}
    assert cl_ruler_mod.cell_verdict(
        {"per_byte": 0.5, "null_per_byte": 0.0, "se_per_byte": 0.1}, cov_low
    ) == "UNPOWERED"


def test_quarantine_check_clean_and_leak():
    probe = np.zeros((1, cl_ruler_mod.FACT_LEN), dtype=np.uint8)

    class _FactContainer:
        def facts(self):
            return np.vstack([probe, probe])

    rep = cl_ruler_mod.quarantine_check(probe, None)
    assert rep["clean"] is True
    assert rep["checked"] == 0
    rep2 = cl_ruler_mod.quarantine_check(probe, {"c": _FactContainer()})
    assert rep2["leaked"] == 1
    assert rep2["clean"] is False


def test_evaluate_cl_rejects_bad_probes():
    with pytest.raises(TypeError):
        cl_ruler_mod.evaluate_cl(None, {"stream": None})
    rng = np.random.default_rng(0)
    stream = cl_ruler_mod.gen_fact_stream(2, 4, rng)
    with pytest.raises(TypeError):
        cl_ruler_mod.evaluate_cl(None, cl_ruler_mod.CLProbes(stream="bad"))
    with pytest.raises(ValueError):
        cl_ruler_mod.evaluate_cl(None, cl_ruler_mod.CLProbes(stream=stream))


@settings(max_examples=25, deadline=None)
@given(n=st.integers(min_value=8, max_value=16))
def test_evaluate_cl_stub_arm_deterministic(n):
    rng = np.random.default_rng(11)
    stream = cl_ruler_mod.gen_fact_stream(2, n, rng)
    probes = cl_ruler_mod.CLProbes(stream=stream)
    r1 = cl_ruler_mod.evaluate_cl(_const_arm(), probes)
    r2 = cl_ruler_mod.evaluate_cl(_const_arm(), probes)
    assert _results_equal(r1.controls, r2.controls)
    for a, b in ((r1.acquire, r2.acquire), (r1.retain_core, r2.retain_core),
                 (r1.retain_store, r2.retain_store),
                 (r1.retain_experts, r2.retain_experts)):
        assert (math.isnan(a) and math.isnan(b)) or a == b


def test_evaluate_cl_store_leak_is_unmeasured():
    rng = np.random.default_rng(11)
    stream = cl_ruler_mod.gen_fact_stream(2, 4, rng)
    facts = stream.facts.reshape(-1, cl_ruler_mod.FACT_LEN)
    probes = cl_ruler_mod.CLProbes(stream=stream, store=facts)
    res = cl_ruler_mod.evaluate_cl(_const_arm(), probes)
    assert cl_ruler_mod.is_measured(res.acquire) is False
    assert res.controls["quarantine"]["status"] == "LEAK"


# ---------------------------------------------------------------------------
# eval/retrieval.py
# ---------------------------------------------------------------------------
@settings(max_examples=25, deadline=None)
@given(text=st.text(alphabet="abc XYZ\n019", min_size=0, max_size=12))
def test_tokenize_only_lowercase_alnum(text):
    toks = retrieval_mod._tokenize(text)
    for t in toks:
        assert t == t.lower()
        assert t.isalnum()
    assert retrieval_mod._tokenize("Hello, WORLD!") == ["hello", "world"]


@settings(max_examples=25, deadline=None)
@given(n=st.integers(min_value=1, max_value=6), k=st.integers(min_value=-1, max_value=7))
def test_recall_at_k_bounds(n, k):
    idx = _identity_index(n)
    qs = [retrieval_mod.Query(idx.matrix()[i], idx.texts[i], f"s{i}") for i in range(n)]
    if not (1 <= k <= n):
        with pytest.raises(ValueError):
            retrieval_mod.recall_at_k(idx, qs, k)
    else:
        r = retrieval_mod.recall_at_k(idx, qs, k)
        assert r.k == k
        assert r.n_queries == n
        assert tuple(r.per_arm) == retrieval_mod.ARMS


def test_recall_at_k_dense_exact():
    n, dim = 8, 8
    idx = _identity_index(n, dim)
    qs = [retrieval_mod.Query(idx.matrix()[i], idx.texts[i], f"s{i}") for i in range(n)]
    for k in (1, 4, 8):
        r = retrieval_mod.recall_at_k(idx, qs, k)
        assert r.per_arm["dense"][k] == 1.0


@settings(max_examples=25, deadline=None)
@given(n=st.integers(min_value=1, max_value=6), dim=st.integers(min_value=1, max_value=6))
def test_recall_at_k_bounded_and_deterministic(n, dim):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(n, dim))
    slots = [retrieval_mod.Slot(f"s{i}", vecs[i], f"doc {i}") for i in range(n)]
    idx = retrieval_mod.SlotIndex(slots)
    qs = [retrieval_mod.Query(vecs[i] + 0.5 * vecs[(i + 1) % n], f"doc {i}", f"s{i}") for i in range(n)]
    ks = sorted(k for k in (1, 4, 8) if k <= n)
    vals = {}
    for k in ks:
        r = retrieval_mod.recall_at_k(idx, qs, k)
        for arm in retrieval_mod.ARMS:
            v = r.per_arm[arm][k]
            assert 0.0 <= v <= 1.0
            vals[(arm, k)] = v
        r2 = retrieval_mod.recall_at_k(idx, qs, k)
        assert r == r2
    for arm in retrieval_mod.ARMS:
        sequence = [vals[(arm, k)] for k in ks]
        assert all(a <= b for a, b in zip(sequence, sequence[1:]))


def test_retrieval_ties_break_by_slot_order():
    n, dim = 4, 4
    v = np.ones(dim)
    slots = [retrieval_mod.Slot(f"s{i}", v.copy(), "same text") for i in range(n)]
    idx = retrieval_mod.SlotIndex(slots)
    qs = [retrieval_mod.Query(v, "same text", f"s{i}") for i in range(n)]
    r1 = retrieval_mod.recall_at_k(idx, qs, 1)
    assert r1.per_arm["dense"][1] == 0.25
    r_all = retrieval_mod.recall_at_k(idx, qs, n)
    for arm in retrieval_mod.ARMS:
        assert r_all.per_arm[arm][n] == 1.0


def test_retrieval_broken_fixtures():
    n, dim = 3, 3
    v = np.eye(n)
    with pytest.raises(ValueError):
        retrieval_mod.SlotIndex([retrieval_mod.Slot("a", v[0]), retrieval_mod.Slot("a", v[1])])
    with pytest.raises(ValueError):
        retrieval_mod.SlotIndex([])
    zero_idx = retrieval_mod.SlotIndex([retrieval_mod.Slot("a", np.zeros(dim))])
    with pytest.raises(ValueError):
        retrieval_mod.recall_at_k(zero_idx, [retrieval_mod.Query(np.zeros(dim), "", "a")], 1)
    idx = retrieval_mod.SlotIndex([retrieval_mod.Slot(f"s{i}", v[i]) for i in range(n)])
    with pytest.raises(ValueError):
        retrieval_mod.recall_at_k(idx, [], 1)
    with pytest.raises(ValueError):
        retrieval_mod.recall_at_k(idx, [retrieval_mod.Query(v[0], "", "nope")], 1)
    with pytest.raises(ValueError):
        retrieval_mod.recall_at_k(idx, [retrieval_mod.Query(np.zeros(dim + 1), "", "s0")], 1)
    with pytest.raises(ValueError):
        retrieval_mod.recall_at_k(idx, [retrieval_mod.Query(v[0], "", "")], 1)
    with pytest.raises(TypeError):
        retrieval_mod.recall_at_k("bad", [retrieval_mod.Query(v[0], "", "s0")], 1)
    with pytest.raises(TypeError):
        retrieval_mod.recall_at_k(idx, ["bad"], 1)


# ---------------------------------------------------------------------------
# data/contamination.py
# ---------------------------------------------------------------------------
def _brute_ngram(corpus, probe, n=contam_mod.NGRAM_SIZE):
    if len(probe) < n:
        return 0, 0, 0.0
    probe_grams = {probe[i : i + n] for i in range(len(probe) - n + 1)}
    remaining = set(probe_grams)
    found = 0
    for i in range(len(corpus) - n + 1):
        gram = corpus[i : i + n]
        if gram in remaining:
            remaining.discard(gram)
            found += 1
            if not remaining:
                break
    total = len(probe_grams)
    return total, found, found / total if total else 0.0


def _brute_exact(corpus, probe):
    long_lines = [line for line in probe.splitlines() if len(line) >= contam_mod.MIN_LINE_BYTES]
    hits = sum(1 for line in long_lines if line in corpus)
    return len(long_lines), hits, hits / len(long_lines) if long_lines else 0.0


@settings(max_examples=25, deadline=None)
@given(n_blocks=st.integers(min_value=1, max_value=3), n_probe=st.integers(min_value=0, max_value=3))
def test_ngram_metrics_match_bruteforce(n_blocks, n_probe):
    block = b"lorem ipsum dolor sit amet "
    corpus = block * n_blocks + b"corpus unique tail bytes"
    probe = block * n_probe + b"probe unique tail bytes"
    assert contam_mod._ngram_metrics(corpus, probe) == _brute_ngram(corpus, probe)


@settings(max_examples=25, deadline=None)
@given(n=st.integers(min_value=0, max_value=40))
def test_ngram_disjoint_is_zero(n):
    corpus = b"A" * max(n, 1)
    probe = b"B" * max(n, 1)
    assert contam_mod._ngram_metrics(corpus, probe) == _brute_ngram(corpus, probe)


def test_ngram_short_probe():
    assert contam_mod._ngram_metrics(b"corpus bytes here", b"short") == (0, 0, 0.0)


@settings(max_examples=25, deadline=None)
@given(share=st.booleans())
def test_exact_metrics_line_variants(share):
    line = b"L" * contam_mod.MIN_LINE_BYTES + b" tail"
    corpus_line = line if share else b"L" * contam_mod.MIN_LINE_BYTES + b" X"
    corpus = b"pre\n" + corpus_line + b"\npost\n"
    probe_line = line if share else b"L" * contam_mod.MIN_LINE_BYTES + b" Y"
    probe = probe_line + b"\n"
    assert contam_mod._exact_metrics(corpus, probe) == _brute_exact(corpus, probe)


@settings(max_examples=25, deadline=None)
@given(data=st.binary(max_size=64), n=st.integers(min_value=1, max_value=8))
def test_hash_windows_deterministic(data, n):
    h1 = contam_mod._hash_windows(bytes(data), n)
    h2 = contam_mod._hash_windows(bytes(data), n)
    assert np.array_equal(h1, h2)


def test_check_overlap_determinism_and_flag(tmp_path):
    corpus = tmp_path / "corpus.txt"
    shared = b"a shared long line that is copied verbatim into the probe text here\n"
    corpus.write_bytes(shared + b"corpus unique content for ngrams\n")
    probe = tmp_path / "probe.txt"
    probe.write_bytes(shared + b"probe unique tail\n")
    r1 = contam_mod.check_overlap(corpus, [probe])
    r2 = contam_mod.check_overlap(corpus, [probe])
    assert r1 == r2
    assert r1.flagged
    stats = r1.per_probe[str(probe)]
    assert stats["exact_ratio"] == 1.0


def test_check_overlap_is_raw_byte_comparison(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_bytes(b"ABC def ghi jkl\n")
    probe = tmp_path / "p.txt"
    probe.write_bytes(b"abc def ghi jkl\n")
    report = contam_mod.check_overlap(corpus, [probe])
    assert not report.flagged
