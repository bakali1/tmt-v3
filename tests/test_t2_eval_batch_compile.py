"""Lane T2-A tests: batched/compiled ArmLogprobs, on-device NLL, #82 overlap memoization."""

from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tmt3.cl import eval as cl_eval
from tmt3.cl import t0_cache
from tmt3.cl.eval_dedup import StageCECacheAdapter, StageEvalCache
from tmt3.core.window_attn import WindowAttention
from tmt3.eval import ce_ruler
from tmt3.eval.ce_ruler import CESlice, OverlapError
from tmt3.eval.ngram import MAX_ORDER, R


class _TinyFrontend(torch.nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 16) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d_model)
        self.head = torch.nn.Linear(d_model, vocab)

    def embed(self, ids):
        return self.emb(ids)

    def logits(self, x):
        return self.head(x)


class _WindowHolder:
    kind = "window"

    def __init__(self, d_model: int, n_heads: int, window: int) -> None:
        self.block = WindowAttention(d_model=d_model, n_heads=n_heads, window=window)


class _TinyWindowModel:
    """Minimal ArmModel-compatible window-only model for exact CPU parity tests."""

    def __init__(
        self,
        *,
        d_model: int = 16,
        n_heads: int = 4,
        n_layers: int = 2,
        window: int = 16,
        vocab: int = 256,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.training = False
        self.frontend = _TinyFrontend(vocab=vocab, d_model=d_model)
        self.blocks = [_WindowHolder(d_model, n_heads, window) for _ in range(n_layers)]
        self.norms = [torch.nn.LayerNorm(d_model) for _ in range(n_layers)]
        self.mlp_norms = [torch.nn.LayerNorm(d_model) for _ in range(n_layers)]
        self.mlps = [
            torch.nn.Sequential(
                torch.nn.Linear(d_model, d_model * 2),
                torch.nn.GELU(),
                torch.nn.Linear(d_model * 2, d_model),
            )
            for _ in range(n_layers)
        ]
        self.final_norm = torch.nn.LayerNorm(d_model)


class _FakeRetrieval:
    """Deterministic A4 retrieval stub returning query-dependent prefixes."""

    def prefix_for(self, query: str | bytes):
        q = query.encode("utf-8") if isinstance(query, str) else bytes(query)
        digest = hashlib.sha256(q).digest()
        # Variable-length prefix (3..11 bytes) so batching exercises alignment.
        length = 3 + (digest[0] % 9)
        return SimpleNamespace(prefix_bytes=digest[:length])


def _reference_logprobs_unbatched(adapter: cl_eval.ArmLogprobs, data: bytes, *, query=None) -> np.ndarray:
    """Exact pre-T2-A per-block unbatched eager reference."""
    raw = bytes(data)
    prefix = b""
    if adapter.retrieval is not None:
        q = query if query is not None else raw[: adapter.retrieval_query_bytes]
        prefix = adapter.retrieval.prefix_for(q).prefix_bytes
    combined = prefix + raw
    n = len(combined)
    out = np.full((n, adapter.vocab), -np.inf, dtype=np.float64)
    if n == 0:
        return out
    out[0] = -math.log(adapter.vocab)
    caches = [None] * len(adapter.model.blocks)
    carry = None
    ids_full = torch.from_numpy(np.frombuffer(combined, dtype=np.uint8).astype(np.int64)).to(adapter.device)
    for start in range(0, n, adapter.block):
        stop = min(start + adapter.block, n)
        ids = ids_full[start:stop][None]
        with torch.no_grad():
            logits, caches = adapter._forward_with_caches(ids, caches)
        logp = torch.log_softmax(logits[0].float(), dim=-1).cpu().numpy()
        if carry is not None:
            out[start] = carry
        out[start + 1 : stop] = logp[: stop - start - 1]
        carry = logp[-1]
    return out[len(prefix) :] if prefix else out


def test_logprobs_batch_and_slice_nll_batch_parity_with_and_without_retrieval():
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=2, window=12, seed=7)
    rng = np.random.default_rng(101)
    items = [
        rng.integers(0, 256, size=length, dtype=np.uint8).tobytes()
        for length in (5, 8, 9, 17, 25, 33, 41)
    ]
    queries = [f"query-{i}" for i in range(len(items))]

    for retrieval in (None, _FakeRetrieval()):
        adapter = cl_eval.ArmLogprobs(
            model, block=8, device=torch.device("cpu"), amp=False, retrieval=retrieval
        )
        # Batched logprobs parity
        batched_lp = adapter.logprobs_batch(items, queries=queries, batch_size=4)
        max_lp_diff = 0.0
        for item, q, got_lp in zip(items, queries, batched_lp):
            ref_lp = _reference_logprobs_unbatched(adapter, item, query=q)
            diff = float(np.max(np.abs(got_lp - ref_lp)))
            max_lp_diff = max(max_lp_diff, diff)
        assert max_lp_diff <= 1e-5, f"logprobs_batch max_abs_diff={max_lp_diff}"

        # Batched NLL parity (including start_offset=0 and chunk-crossing offsets)
        offsets = [0, 1, 2, 7, 8, 15, 16]
        got_nlls = adapter.slice_nll_batch(
            items, queries=queries, start_offsets=offsets, batch_size=3
        )
        max_nll_diff = 0.0
        for item, q, off, got_nll in zip(items, queries, offsets, got_nlls):
            ref_lp = _reference_logprobs_unbatched(adapter, item, query=q)
            targets = np.frombuffer(item, dtype=np.uint8)[off:]
            ref_nll = float(-ref_lp[np.arange(off, len(item)), targets].mean())
            max_nll_diff = max(max_nll_diff, abs(got_nll - ref_nll))
        assert max_nll_diff <= 1e-5, f"slice_nll_batch max_abs_diff={max_nll_diff}"


def test_evaluate_ce_sets_batched_parity_and_overlap_fields():
    ce_ruler._clear_ngram_cache()
    ce_ruler._clear_overlap_cache()
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=2, window=16, seed=11)
    rng = np.random.default_rng(202)
    blob_len = ce_ruler.min_disjoint_bytes(3, 20_000)
    slices = {
        "dom_a": rng.integers(0, 128, size=blob_len, dtype=np.uint8).tobytes(),
        "dom_b": rng.integers(0, 128, size=blob_len, dtype=np.uint8).tobytes(),
    }
    train_data = rng.integers(128, 256, size=4096, dtype=np.uint8).tobytes()
    ngram_train = train_data[:1024]

    adapter = cl_eval.ArmLogprobs(model, block=1024, device=torch.device("cpu"), amp=False)
    got = cl_eval.evaluate_ce_sets(
        adapter,
        slices,
        train_data=train_data,
        ngram_train=ngram_train,
        n_slices=3,
        slice_bytes=20_000,
        max_eval_bytes=blob_len,
    )
    assert got["overlap_guard"] is True
    assert got["overlap_guard_bytes"] == len(train_data)

    # Compare against unbatched ce_ruler.evaluate_ce through a plain logprobs wrapper.
    class _UnbatchedWrapper:
        def logprobs(self, data: bytes):
            return adapter.logprobs(data)

    ref = ce_ruler.evaluate_ce(
        _UnbatchedWrapper(),
        slices,
        train_data=train_data,
        ngram_train=ngram_train,
        n_slices=3,
        slice_bytes=20_000,
    )
    assert abs(got["nats_per_byte"] - ref.nats_per_byte) <= 1e-5
    assert abs(got["se"] - ref.se) <= 1e-5
    for dom in ("dom_a", "dom_b"):
        assert abs(got["per_domain_nats_per_byte"][dom] - ref.per_domain[dom]) <= 1e-5
        assert abs(got["ngram_baseline_nats_per_byte"][dom] - ref.ngram_baseline[dom]) == 0.0


def test_score_synth_fact_eval_256_queries_batched_parity_and_overlap():
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=2, window=16, seed=19)
    rng = np.random.default_rng(303)
    cards = {}
    queries = []
    for i in range(128):
        fid = f"card_{i}"
        dom = ("T1", "T2", "T3")[i % 3]
        secret = f"val{i}_{int(rng.integers(100, 999))}"
        cards[fid] = SimpleNamespace(
            fid=fid, domain=dom, text=f"Fact {i} has unique secret {secret}."
        )
        # Variable-length prompts and golds across 256 queries (2 per card).
        pad = " word" * (i % 7)
        queries.append(
            SimpleNamespace(
                qid=f"q_{i}_a",
                fid=fid,
                kind="exact_span",
                domain=dom,
                prompt=f"What is secret {i}{pad}?",
                gold=secret,
            )
        )
        queries.append(
            SimpleNamespace(
                qid=f"q_{i}_b",
                fid=fid,
                kind="generation",
                domain=dom,
                prompt=f"Recall fact {i}{pad}.",
                gold=f"is {secret}",
            )
        )
    assert len(queries) == 256
    clean_train = b"unrelated corpus text " * 200
    adapter = cl_eval.ArmLogprobs(model, block=12, device=torch.device("cpu"), amp=False)

    batched = cl_eval.score_synth_fact_eval(
        adapter, cards, queries, train_data=clean_train, check_overlap=True, batch_size=32
    )
    assert batched["status"] == "MEASURED"
    assert batched["n_queries"] == 256
    assert batched["overlap_guard"] is True

    # Verify parity against unbatched reference on a representative subset covering all lengths.
    max_diff = 0.0
    for idx in range(0, 256, 8):
        q = queries[idx]
        ctx = q.prompt.encode("utf-8") + b" "
        gold = q.gold.encode("utf-8")
        ref_lp = _reference_logprobs_unbatched(adapter, ctx + gold, query=q.prompt)
        pos = np.arange(len(ctx), len(ctx) + len(gold))
        tgt = np.frombuffer(gold, dtype=np.uint8)
        ref_nll = float(-ref_lp[pos, tgt].mean())
        got_nll = batched["per_query"][idx]["nats_per_byte"]
        max_diff = max(max_diff, abs(got_nll - ref_nll))
    assert max_diff <= 1e-5, f"synth_fact_eval max_abs_diff={max_diff}"

    # Strict overlap failure on repeated calls.
    leaked_train = clean_train + cards["card_10"].text.encode("utf-8")
    for _ in range(2):
        with pytest.raises(OverlapError):
            cl_eval.score_synth_fact_eval(
                adapter, cards, queries[:4], train_data=leaked_train, check_overlap=True
            )


def test_no_per_block_cpu_or_numpy_sync_in_fast_path(monkeypatch):
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=1, window=8, seed=23)
    adapter = cl_eval.ArmLogprobs(model, block=8, device=torch.device("cpu"), amp=False)
    # 5 blocks (40 bytes / 8 bytes per block).
    data_list = [bytes((i + j) % 256 for j in range(40)) for i in range(4)]

    cpu_calls = 0
    orig_cpu = torch.Tensor.cpu

    def counted_cpu(self, *args, **kwargs):
        nonlocal cpu_calls
        cpu_calls += 1
        return orig_cpu(self, *args, **kwargs)

    numpy_calls = 0
    orig_numpy = torch.Tensor.numpy

    def counted_numpy(self, *args, **kwargs):
        nonlocal numpy_calls
        numpy_calls += 1
        return orig_numpy(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counted_cpu)
    monkeypatch.setattr(torch.Tensor, "numpy", counted_numpy)

    # slice_nll_batch: 1 sync for nll_sum + 1 for all_finite (2 total, NOT 5 blocks).
    nlls = adapter.slice_nll_batch(data_list, start_offsets=[1] * 4, batch_size=4)
    assert len(nlls) == 4
    assert cpu_calls == 2, f"expected 2 .cpu() calls total for 5-block batch, got {cpu_calls}"
    assert numpy_calls == 0, f"expected 0 .numpy() calls in slice_nll_batch, got {numpy_calls}"

    # _logprobs_combined: 1 .cpu() and 1 .numpy() total across 5 blocks.
    cpu_calls = 0
    numpy_calls = 0
    lp = adapter._logprobs_combined(data_list[0])
    assert lp.shape == (40, 256)
    assert cpu_calls == 1, f"expected 1 .cpu() call total for 5-block _logprobs_combined, got {cpu_calls}"
    assert numpy_calls == 1, f"expected 1 .numpy() call total for 5-block _logprobs_combined, got {numpy_calls}"


def test_optional_torch_compile_cpu_fallback_and_error_fallback(monkeypatch):
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=1, window=8, seed=29)
    data = bytes(range(24))

    eager = cl_eval.ArmLogprobs(model, block=8, device=torch.device("cpu"), compile=False)
    compiled_cpu = cl_eval.ArmLogprobs(model, block=8, device=torch.device("cpu"), compile=True)
    lp_eager = eager.logprobs(data)
    lp_comp = compiled_cpu.logprobs(data)
    assert compiled_cpu._compile_active is False
    assert compiled_cpu._compile_fallback_reason == "cpu_eager_fallback"
    assert float(np.max(np.abs(lp_eager - lp_comp))) == 0.0

    # Simulate compile raising on a non-CPU device -> clean fallback to eager.
    def boom_compile(fn, **kwargs):
        raise RuntimeError("compile unsupported")

    monkeypatch.setattr(torch, "compile", boom_compile)
    fake_device = SimpleNamespace(type="cuda")
    fallback = cl_eval.ArmLogprobs(model, block=8, device=fake_device, compile=True)
    fn = fallback._get_forward_fn()
    assert fn == fallback._forward_with_caches
    assert fallback._compile_active is False
    assert "compile unsupported" in (fallback._compile_fallback_reason or "")


def test_overlap_guard_memoization_and_fail_closed_on_128_and_512(monkeypatch):
    ce_ruler._clear_overlap_cache()
    rng = np.random.default_rng(404)
    train_data = rng.integers(0, 128, size=4096, dtype=np.uint8).tobytes()
    slices_clean = [
        CESlice("d", rng.integers(128, 256, size=20_001, dtype=np.uint8).tobytes(), start=i * 20_001, end=(i + 1) * 20_001, source_id="d")
        for i in range(3)
    ]

    scan_calls = 0
    orig_partial = ce_ruler._has_partial_byte_overlap

    def counted_partial(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return orig_partial(*args, **kwargs)

    monkeypatch.setattr(ce_ruler, "_has_partial_byte_overlap", counted_partial)

    # First call scans; second identical clean call hits cache with 0 scans.
    ce_ruler._overlap_guard(slices_clean, train_data, slice_mode="disjoint")
    assert ce_ruler._OVERLAP_CACHE_MISSES == 1
    assert ce_ruler._OVERLAP_CACHE_HITS == 0
    first_scans = scan_calls
    assert first_scans > 0

    ce_ruler._overlap_guard(slices_clean, train_data, slice_mode="disjoint")
    assert ce_ruler._OVERLAP_CACHE_HITS == 1
    assert scan_calls == first_scans

    # Changing slice_mode misses cache.
    ce_ruler._overlap_guard(slices_clean, train_data, slice_mode="legacy_overlap")
    assert ce_ruler._OVERLAP_CACHE_MISSES == 2

    # 128 B boundary overlap MUST ALWAYS raise OverlapError (never cached).
    s_128 = bytearray(rng.integers(128, 256, size=20_001, dtype=np.uint8).tobytes())
    s_128[:128] = train_data[200:328]
    bad_128 = [CESlice("d", bytes(s_128), start=0, end=20_001, source_id="d")]
    for _ in range(3):
        with pytest.raises(OverlapError):
            ce_ruler._overlap_guard(bad_128, train_data, slice_mode="disjoint")

    # 512 B interior overlap MUST ALWAYS raise OverlapError (never cached).
    s_512 = bytearray(rng.integers(128, 256, size=20_001, dtype=np.uint8).tobytes())
    s_512[5000:5512] = train_data[1000:1512]
    bad_512 = [CESlice("d", bytes(s_512), start=0, end=20_001, source_id="d")]
    for _ in range(3):
        with pytest.raises(OverlapError):
            ce_ruler._overlap_guard(bad_512, train_data, slice_mode="disjoint")


def test_non_finite_logprob_raises_in_slice_nll_batch():
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=1, window=8, seed=31)
    adapter = cl_eval.ArmLogprobs(model, block=8, device=torch.device("cpu"))
    orig_fwd = adapter._forward_with_caches

    def nan_fwd(ids, caches):
        logits, nc = orig_fwd(ids, caches)
        logits = logits.clone()
        logits[:, -1, :] = float("nan")
        return logits, nc

    adapter._forward_with_caches = nan_fwd
    with pytest.raises(ValueError, match="non-finite"):
        adapter.slice_nll_batch([bytes(range(16)), bytes(range(16))], start_offsets=[1, 1])


def test_per_slice_nll_sha256_and_stage_eval_cache_compatibility():
    ce_ruler._clear_ngram_cache()
    ce_ruler._clear_overlap_cache()
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=1, window=16, seed=37)
    rng = np.random.default_rng(505)
    ngram_train = rng.integers(0, 256, size=1024, dtype=np.uint8).tobytes()
    blob_len = ce_ruler.min_disjoint_bytes(3, 20_000)
    slices = {"d": rng.integers(0, 128, size=blob_len, dtype=np.uint8).tobytes()}

    # #78 StageEvalCache wrapping ArmLogprobs preserves scalar dedup + evaluate_ce_sets.
    base_adapter = cl_eval.ArmLogprobs(model, block=1024, device=torch.device("cpu"))
    stack = SimpleNamespace(
        config=SimpleNamespace(top_k=1),
        d_model=16,
        router=SimpleNamespace(is_proto=True, _proto_idx=torch.tensor([[0]], dtype=torch.long)),
        _key_cache={},
        _key_cache_stats={"hits": 0, "misses": 0},
        _key_cache_model_id=None,
        key_cache_stats=lambda: {"hits": 0, "misses": 0},
        set_label_policy=lambda p: None,
    )
    cache = StageEvalCache()
    wrapped = StageCECacheAdapter(base_adapter, cache, stack, model)
    res = cl_eval.evaluate_ce_sets(
        wrapped, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len
    )
    assert res["status"] == "MEASURED"
    assert len(cache._slice_ce) == 3

    # #75 per_slice_nll_sha256 present and fail-closed on tamper.
    names = ("T1_eval", "T2_eval", "T3_eval", "fw_retain_eval", "probes_eval", "probes_eval_shift", "synth_fact_eval")
    point = {k: {"status": "MEASURED", "val": 1.0} for k in names}
    point["fw_retain_eval"] = {
        "status": "MEASURED",
        "routed_expert": 0,
        "ngram_baseline_bpb": res["ngram_baseline_bpb"],
    }
    snap = t0_cache._snapshot(point, stack, ngram=ngram_train, code_hash_value="a" * 64)
    digest = snap["ngram_cache"]["per_slice_nll_sha256"]
    assert isinstance(digest, str) and len(digest) == 64

    ce_ruler._clear_ngram_cache()
    tampered = {**snap, "ngram_cache": {**snap["ngram_cache"], "per_slice_nll_sha256": "0" * 64}}
    t0_cache._restore(tampered, stack, model, torch, torch.device("cpu"), ngram=ngram_train, code_hash_value="a" * 64)
    assert len(ce_ruler._IMPORTED_NGRAM_HASH_CACHE) == 0
    ce_ruler._clear_ngram_cache()
    ce_ruler._clear_overlap_cache()
