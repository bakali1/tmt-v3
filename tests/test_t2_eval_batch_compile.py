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


def _make_proto_arm_model_and_stack(seed: int = 123, n_experts: int = 4):
    """Build a tiny real ArmModel + proto-routed ExpertStack with distinct experts."""
    from tmt3.moe import experts as moe_experts
    from tmt3.train import pretrain

    torch.manual_seed(seed)
    cfg = pretrain.PretrainConfig(
        arm="window",
        d_model=32,
        n_layers=2,
        d_ff=64,
        window=16,
        seq_len=32,
        seed=seed,
    )
    model = pretrain.ArmModel(cfg)
    stack = moe_experts.attach_adapter_moe(
        model,
        moe_experts.ExpertConfig(
            n_experts=n_experts,
            max_experts=n_experts,
            rank=8,
            alpha=16.0,
            top_k=1,
            routing="proto",
            warmup_steps=0,
            aux_alpha=0.0,
            capacity_factor=None,
            seed=seed,
        ),
    )
    # Give every expert distinct non-zero LoRA A and B weights so any misroute alters NLL.
    nonzero_a = 0
    nonzero_b = 0
    with torch.no_grad():
        for name, param in stack.named_parameters():
            if name.endswith("_A"):
                param.normal_(0.0, 0.25)
                nonzero_a += int(param.count_nonzero().item())
            elif name.endswith("_B"):
                param.normal_(0.0, 0.25)
                nonzero_b += int(param.count_nonzero().item())
        # Seed filled orthonormal-ish centroids with distinct directions.
        centroids = torch.randn(n_experts, cfg.d_model)
        centroids = torch.nn.functional.normalize(centroids, dim=-1)
        stack.router.proto_centroids.copy_(centroids)
        stack.router.proto_filled.fill_(True)
        stack.router.proto_counts.fill_(1)
        stack.router.active_mask.fill_(True)
    assert nonzero_a > 0, "expected nonzero *_A LoRA weights in ExpertStack fixture"
    assert nonzero_b > 0, "expected nonzero *_B LoRA weights in ExpertStack fixture"
    model.eval()
    return model, stack


def test_real_expertstack_proto_pinned_batch_zero_misroutes_and_no_cache_contamination():
    """Regression for P1 #1 & P1 #2: [1, 1] pinned _proto_idx must broadcast to [B, 1]."""
    ce_ruler._clear_ngram_cache()
    ce_ruler._clear_overlap_cache()
    model, stack = _make_proto_arm_model_and_stack(seed=71, n_experts=4)
    rng = np.random.default_rng(707)

    # Record every actual route chosen inside _route_proto.
    observed_routes: list[int] = []
    orig_route_proto = stack.router._route_proto

    def recording_route_proto(pooled):
        out = orig_route_proto(pooled)
        observed_routes.extend(int(v) for v in out.top_idx.reshape(-1).tolist())
        return out

    stack.router._route_proto = recording_route_proto

    # 1. Pinned B=3 CE blocks (3 slices x 20,001 bytes with block=256 => 237 block rows).
    blob_len = ce_ruler.min_disjoint_bytes(3, 20_000)
    slices = {"dom": rng.integers(0, 128, size=blob_len, dtype=np.uint8).tobytes()}
    ngram_train = rng.integers(128, 256, size=1024, dtype=np.uint8).tobytes()
    pinned_slot = 2
    stack.router.pin_proto_slot(pinned_slot)

    ref_adapter = cl_eval.ArmLogprobs(model, block=256, device=torch.device("cpu"), batch_size=1)
    batched_adapter = cl_eval.ArmLogprobs(model, block=256, device=torch.device("cpu"), batch_size=3)

    # Reference B=1 CE.
    ref_cache = StageEvalCache()
    ref_wrapped = StageCECacheAdapter(ref_adapter, ref_cache, stack, model)
    ref_res = cl_eval.evaluate_ce_sets(
        ref_wrapped, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len
    )

    # Batched B=3 CE with StageEvalCache.
    observed_routes.clear()
    bat_cache = StageEvalCache()
    bat_wrapped = StageCECacheAdapter(batched_adapter, bat_cache, stack, model)
    bat_res = cl_eval.evaluate_ce_sets(
        bat_wrapped, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len
    )
    wrong_ce_routes = sum(1 for r in observed_routes if r != pinned_slot)
    assert len(observed_routes) > 0
    assert wrong_ce_routes == 0, f"expected 0 wrong CE routes, got {wrong_ce_routes}/{len(observed_routes)}"
    assert abs(bat_res["nats_per_byte"] - ref_res["nats_per_byte"]) <= 1e-5

    # Verify cached slice CE matches B=1 reference (zero cache contamination).
    assert len(bat_cache._slice_ce) == 3
    for key, bat_nll in bat_cache._slice_ce.items():
        assert key in ref_cache._slice_ce
        assert abs(bat_nll - ref_cache._slice_ce[key]) <= 1e-5

    # 2. Pinned 256 synth queries scored with StageCECacheAdapter wrapping ArmLogprobs.
    cards = {}
    queries = []
    for i in range(128):
        fid = f"c_{i}"
        dom = ("T1", "T2", "T3")[i % 3]
        secret = f"tok{i}_{int(rng.integers(10, 99))}"
        cards[fid] = SimpleNamespace(fid=fid, domain=dom, text=f"Card {i} secret {secret}.")
        queries.append(
            SimpleNamespace(qid=f"q_{i}_0", fid=fid, kind="exact_span", domain=dom, prompt=f"Secret {i}?", gold=secret)
        )
        queries.append(
            SimpleNamespace(qid=f"q_{i}_1", fid=fid, kind="generation", domain=dom, prompt=f"Recall {i}.", gold=f"is {secret}")
        )
    assert len(queries) == 256

    stack.router.pin_proto_slot(pinned_slot)
    ref_synth = cl_eval.score_synth_fact_eval(ref_adapter, cards, queries, check_overlap=False, batch_size=1)

    observed_routes.clear()
    bat_synth_cache = StageEvalCache()
    bat_synth_wrapped = StageCECacheAdapter(batched_adapter, bat_synth_cache, stack, model)
    bat_synth = cl_eval.score_synth_fact_eval(bat_synth_wrapped, cards, queries, check_overlap=False, batch_size=32)

    wrong_synth_routes = sum(1 for r in observed_routes if r != pinned_slot)
    assert len(observed_routes) > 0
    assert wrong_synth_routes == 0, f"expected 0 wrong synth routes, got {wrong_synth_routes}/{len(observed_routes)}"
    max_synth_diff = max(
        abs(a["nats_per_byte"] - b["nats_per_byte"])
        for a, b in zip(bat_synth["per_query"], ref_synth["per_query"])
    )
    assert max_synth_diff <= 1e-5, f"pinned synth max NLL error={max_synth_diff}"
    # Verify StageEvalCache span cache was populated and hits on second call.
    assert len(bat_synth_cache._span_ce) == 256
    bat_synth_2 = cl_eval.score_synth_fact_eval(bat_synth_wrapped, cards, queries, check_overlap=False, batch_size=32)
    assert bat_synth_cache.span_hits == 256
    assert bat_synth_2["nats_per_byte"] == bat_synth["nats_per_byte"]


def test_real_expertstack_incompatible_proto_idx_not_broadcast():
    """M != 1 and M != B must NOT be silently broadcast."""
    model, stack = _make_proto_arm_model_and_stack(seed=73, n_experts=4)
    # Set centroids to distinct values and force _proto_idx shape [2, 1] with pooled B=3.
    stack.router._proto_idx = torch.tensor([[3], [3]], dtype=torch.long)
    pooled = torch.randn(3, stack.d_model)
    out = stack.router._route_proto(pooled)
    assert tuple(out.top_idx.shape) == (3, 1)
    # Compute expected nearest filled slot (should NOT be forced to 3 unless argmax happens to be 3).
    keys = stack.router._normalize(pooled.detach())
    expected = (keys @ stack.router.proto_centroids.T).argmax(dim=-1, keepdim=True)
    assert torch.equal(out.top_idx, expected)


def test_real_expertstack_unpinned_grouped_batch_zero_flips_and_parity():
    """Unpinned multi-doc synth queries grouped by assigned slot match B=1 with 0 flips."""
    model, stack = _make_proto_arm_model_and_stack(seed=83, n_experts=4)
    rng = np.random.default_rng(808)
    prompts = [f"Query {i} payload " + ("x" * (i % 13)) for i in range(64)]
    golds = [f"ans_{i}_{int(rng.integers(100, 999))}" for i in range(64)]

    adapter = cl_eval.ArmLogprobs(model, block=16, device=torch.device("cpu"), batch_size=16)

    # Scalar B=1 unpinned reference.
    ref_slots: list[int] = []
    ref_nlls: list[float] = []
    for p, g in zip(prompts, golds):
        ctx = p.encode("utf-8") + b" "
        gb = g.encode("utf-8")
        ids = torch.from_numpy(np.frombuffer(ctx, dtype=np.uint8).astype(np.int64))[None]
        with torch.no_grad():
            key = stack.extract_keys(model, ids)
            slot = int(stack.proto_assign(key, update=False).reshape(-1)[0].item())
        stack.router._proto_idx = torch.tensor([[slot]], dtype=torch.long)
        ref_slots.append(slot)
        ref_nlls.append(adapter.score_span_ce(ctx, gb, query=p))

    # Batched per-slot grouped scoring with pinned [1, 1] route per slot.
    observed_slots: list[int] = []
    orig_route_proto = stack.router._route_proto

    def rec(pooled):
        out = orig_route_proto(pooled)
        observed_slots.extend(int(v) for v in out.top_idx.reshape(-1).tolist())
        return out

    stack.router._route_proto = rec
    by_slot: dict[int, list[int]] = {}
    for i, slot in enumerate(ref_slots):
        by_slot.setdefault(slot, []).append(i)

    bat_nlls = [0.0] * len(prompts)
    flips = 0
    for slot, idxs in by_slot.items():
        observed_slots.clear()
        stack.router.pin_proto_slot(slot)
        combined = [prompts[i].encode("utf-8") + b" " + golds[i].encode("utf-8") for i in idxs]
        offsets = [len(prompts[i].encode("utf-8")) + 1 for i in idxs]
        vals = adapter.slice_nll_batch(combined, start_offsets=offsets, batch_size=8)
        flips += sum(1 for s in observed_slots if s != slot)
        for i, v in zip(idxs, vals):
            bat_nlls[i] = v

    assert flips == 0, f"expected 0 unpinned routing flips, got {flips}"
    max_diff = max(abs(a - b) for a, b in zip(bat_nlls, ref_nlls))
    assert max_diff <= 1e-5, f"unpinned grouped batch max NLL diff={max_diff}"


def test_lazy_backend_compiler_failed_falls_back_cleanly_to_eager(monkeypatch):
    """Regression for P2: lazy BackendCompilerFailed on first call disarms compile and falls back."""
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=1, window=8, seed=91)
    data = bytes(range(24))

    class BackendCompilerFailed(Exception):
        pass

    compile_calls = 0

    def fake_compile(fn, **kwargs):
        assert kwargs.get("dynamic") is True

        def wrapped(*args, **wkwargs):
            nonlocal compile_calls
            compile_calls += 1
            raise BackendCompilerFailed("inductor boom on first call")

        return wrapped

    monkeypatch.setattr(torch, "compile", fake_compile)
    fake_device = SimpleNamespace(type="cuda")
    eager = cl_eval.ArmLogprobs(model, block=8, device=torch.device("cpu"), compile=False)
    # Build compiled adapter with fake cuda device, then swap tensor creation to cpu via eager ref.
    comp = cl_eval.ArmLogprobs(model, block=8, device=fake_device, compile=True)
    # Drive _forward directly with CPU tensor to verify lazy failure fallback.
    comp._caches = [None] * len(model.blocks)
    ids = torch.arange(8, dtype=torch.long)[None]
    with pytest.warns(RuntimeWarning, match="falling back to eager"):
        logits_comp_1 = comp._forward(ids)
    assert compile_calls == 1
    assert comp._compile_active is False
    assert comp._compiled_forward is None
    assert "BackendCompilerFailed" in (comp._compile_fallback_reason or "")

    # Subsequent calls go straight to eager without re-invoking compiled wrapper or warning.
    comp._caches = [None] * len(model.blocks)
    logits_comp_2 = comp._forward(ids)
    assert compile_calls == 1

    eager._caches = [None] * len(model.blocks)
    logits_eager = eager._forward(ids)
    assert float(torch.max(torch.abs(logits_comp_1 - logits_eager)).item()) == 0.0
    assert float(torch.max(torch.abs(logits_comp_2 - logits_eager)).item()) == 0.0

    # Non-compile RuntimeError must NOT be swallowed.
    def failing_runtime(fn, **kwargs):
        def wrapped(*args, **wkwargs):
            raise ValueError("genuine runtime bug")

        return wrapped

    monkeypatch.setattr(torch, "compile", failing_runtime)
    comp2 = cl_eval.ArmLogprobs(model, block=8, device=fake_device, compile=True)
    comp2._caches = [None] * len(model.blocks)
    with pytest.raises(ValueError, match="genuine runtime bug"):
        comp2._forward(ids)


def test_real_expertstack_per_doc_route_alignment_and_no_stale_broadcast():
    """Regression for P1 #1: per-doc [B, 1] routes must not misalign on length-sort,
    and an unpinned stale singleton [1, 1] _proto_idx must NOT broadcast across docs.
    """
    model, stack = _make_proto_arm_model_and_stack(seed=97, n_experts=4)
    # Explicitly assert nonzero *_B weights are active in this test.
    b_nonzero = sum(
        int(p.count_nonzero().item())
        for n, p in stack.named_parameters()
        if n.endswith("_B")
    )
    assert b_nonzero > 0

    # Variable-length docs so length-sorting would reorder indices [0, 1, 2, 3].
    items = [
        b"A" * 60,   # longest -> would move to end if sorted
        b"B" * 12,   # shortest -> would move to start if sorted
        b"C" * 44,
        b"D" * 24,
    ]
    per_doc_slots = [3, 0, 2, 1]
    start_offsets = [4, 4, 4, 4]

    batched_adapter = cl_eval.ArmLogprobs(model, block=16, device=torch.device("cpu"), batch_size=4)
    ref_adapter = cl_eval.ArmLogprobs(model, block=16, device=torch.device("cpu"), batch_size=1)

    # Scalar B=1 reference with exact per-doc slot.
    ref_nlls = []
    ref_lps = []
    for item, off, slot in zip(items, start_offsets, per_doc_slots):
        stack.router.pin_proto_slot(slot)
        ref_nlls.append(ref_adapter.score_span_ce(item[:off], item[off:]))
        ref_lps.append(ref_adapter.logprobs(item))

    # 1. Per-doc [N, 1] unpinned _proto_idx through slice_nll_batch & logprobs_batch.
    stack.router._proto_idx = torch.tensor(per_doc_slots, dtype=torch.long).reshape(-1, 1)
    stack.router.clear_proto_pin()
    got_nlls = batched_adapter.slice_nll_batch(items, start_offsets=start_offsets, batch_size=4)
    got_lps = batched_adapter.logprobs_batch(items, batch_size=4)
    max_nll_diff = max(abs(a - b) for a, b in zip(got_nlls, ref_nlls))
    max_lp_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(got_lps, ref_lps))
    assert max_nll_diff <= 1e-5, f"per-doc route misalignment NLL diff={max_nll_diff}"
    assert max_lp_diff <= 1e-5, f"per-doc route misalignment logprob diff={max_lp_diff}"

    # Original [N, 1] _proto_idx must be restored cleanly.
    assert tuple(stack.router._proto_idx.shape) == (len(items), 1)
    assert stack.router._proto_idx.reshape(-1).tolist() == per_doc_slots

    # 2. Stale unpinned singleton [1, 1] _proto_idx must NOT broadcast across B>1 docs.
    stale_slot = 2
    stack.router._proto_idx = torch.tensor([[stale_slot]], dtype=torch.long)
    stack.router.clear_proto_pin()
    assert batched_adapter._eval_batch_safety()[0] is False

    # Router-level check: bare forward with B=4 must use nearest centroid, NOT broadcast stale slot 2.
    pooled = torch.randn(4, stack.d_model)
    out = stack.router._route_proto(pooled)
    keys = stack.router._normalize(pooled.detach())
    expected_nearest = (keys @ stack.router.proto_centroids.T).argmax(dim=-1, keepdim=True)
    assert torch.equal(out.top_idx, expected_nearest)

    # Adapter-level check: slice_nll_batch under stale unpinned [1, 1] matches B=1 nearest-centroid ref.
    stack.router._proto_idx = None
    stack.router.clear_proto_pin()
    nearest_ref_nlls = [ref_adapter.score_span_ce(item[:off], item[off:]) for item, off in zip(items, start_offsets)]
    stack.router._proto_idx = torch.tensor([[stale_slot]], dtype=torch.long)
    stack.router.clear_proto_pin()
    stale_got_nlls = batched_adapter.slice_nll_batch(items, start_offsets=start_offsets, batch_size=4)
    stale_diff = max(abs(a - b) for a, b in zip(stale_got_nlls, nearest_ref_nlls))
    # Verify stale [1, 1] stayed unbatched and did not force all docs to stale_slot.
    assert stale_diff <= 1e-5, f"stale singleton broadcast diff={stale_diff}"


def test_b2_warmup_and_b3_capacity_stay_at_batch_size_1():
    """Regression for P1 #3: B2 warmup and B3 capacity-limited arms must run at B=1
    (zero dropped contributions, Delta == 0.0), while safe modes allow batching.
    """
    from tmt3.moe import experts as moe_experts
    from tmt3.train import pretrain
    import importlib.util
    from pathlib import Path

    import sys
    spec = importlib.util.spec_from_file_location("run_phase4b_moe", Path("tools/run_phase4b_moe.py"))
    assert spec is not None and spec.loader is not None
    p4b = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = p4b
    spec.loader.exec_module(p4b)

    cuda_dev = SimpleNamespace(type="cuda")
    cpu_dev = SimpleNamespace(type="cpu")

    def _make_nonproto_stack(routing, *, n_experts, warmup_steps, capacity_factor, seed):
        torch.manual_seed(seed)
        mcfg = pretrain.PretrainConfig(
            arm="window", d_model=32, n_layers=1, d_ff=64, window=16, seq_len=32, seed=seed
        )
        m = pretrain.ArmModel(mcfg)
        st = moe_experts.attach_adapter_moe(
            m,
            moe_experts.ExpertConfig(
                n_experts=n_experts,
                max_experts=n_experts,
                rank=8,
                alpha=16.0,
                top_k=1,
                routing=routing,
                warmup_steps=warmup_steps,
                aux_alpha=0.0,
                capacity_factor=capacity_factor,
                seed=seed,
            ),
        )
        with torch.no_grad():
            for name, param in st.named_parameters():
                if name.endswith(("_A", "_B")):
                    param.normal_(0.0, 0.25)
        m.eval()
        return m, st

    # B2-style warmup + capacity-limited model.
    b2_model, b2_stack = _make_nonproto_stack(
        "learned", n_experts=4, warmup_steps=100, capacity_factor=1.25, seed=101
    )
    b2_cfg = SimpleNamespace(batch_size=8, arm_norm="B2")
    assert p4b._safe_eval_batch_size(b2_cfg, b2_stack, cuda_dev) == 1
    assert p4b._safe_eval_batch_size(b2_cfg, b2_stack, cpu_dev) == 1

    # B3-style capacity-limited model.
    b3_model, b3_stack = _make_nonproto_stack(
        "learned", n_experts=4, warmup_steps=50, capacity_factor=1.25, seed=102
    )
    b3_cfg = SimpleNamespace(batch_size=8, arm_norm="B3")
    assert p4b._safe_eval_batch_size(b3_cfg, b3_stack, cuda_dev) == 1
    assert p4b._safe_eval_batch_size(b3_cfg, b3_stack, cpu_dev) == 1

    # Safe modes allow batch_size > 1 on CUDA (and B=1 on CPU for #78 parity).
    _, b0_stack = _make_nonproto_stack(
        "oracle", n_experts=4, warmup_steps=0, capacity_factor=None, seed=103
    )
    b0_cfg = SimpleNamespace(batch_size=8, arm_norm="B0")
    assert p4b._safe_eval_batch_size(b0_cfg, b0_stack, cuda_dev) == 8
    assert p4b._safe_eval_batch_size(b0_cfg, b0_stack, cpu_dev) == 1

    _, b1_stack = _make_nonproto_stack(
        "learned", n_experts=1, warmup_steps=0, capacity_factor=None, seed=104
    )
    b1_cfg = SimpleNamespace(batch_size=8, arm_norm="B1")
    assert p4b._safe_eval_batch_size(b1_cfg, b1_stack, cuda_dev) == 8

    _, proto_stack = _make_proto_arm_model_and_stack(seed=105, n_experts=4)
    proto_cfg = SimpleNamespace(batch_size=8, arm_norm="B4_PROTO")
    assert p4b._safe_eval_batch_size(proto_cfg, proto_stack, cuda_dev) == 8

    # End-to-end ArmLogprobs check: B2 and B3 stay strictly at B=1, dropped_fraction == 0.0, Delta == 0.0.
    items = [b"x" * 20, b"y" * 12, b"z" * 28, b"w" * 16]
    offsets = [4, 4, 4, 4]
    for arm_name, model, stack in (("B2", b2_model, b2_stack), ("B3", b3_model, b3_stack)):
        observed_drops: list[float] = []
        observed_bsz: list[int] = []
        orig_route = stack.router.route

        def recording_route(pooled, *, _orig=orig_route, _d=observed_drops, _b=observed_bsz, **kw):
            out = _orig(pooled, **kw)
            _b.append(int(pooled.shape[0]))
            _d.append(float(out.dropped_fraction.item()))
            return out

        stack.router.route = recording_route
        ref = cl_eval.ArmLogprobs(model, block=16, device=torch.device("cpu"), batch_size=1)
        bat = cl_eval.ArmLogprobs(model, block=16, device=torch.device("cpu"), batch_size=4)
        assert bat._eval_batch_safety()[0] is False
        ref_vals = [ref.score_span_ce(it[:off], it[off:]) for it, off in zip(items, offsets)]
        observed_drops.clear()
        observed_bsz.clear()
        bat_vals = bat.slice_nll_batch(items, start_offsets=offsets, batch_size=4)
        assert max(observed_bsz) == 1, f"{arm_name} ran with batch size > 1: {observed_bsz}"
        assert max(observed_drops) == 0.0, f"{arm_name} dropped contributions: {observed_drops}"
        max_diff = max(abs(a - b) for a, b in zip(bat_vals, ref_vals))
        assert max_diff == 0.0, f"{arm_name} expected exact 0.0 diff, got {max_diff}"


def test_phase4b_evaluate_stage_moe_wires_batch_size_and_compile(monkeypatch):
    """Default eval_compile=False in both run_phase4b_moe.py and run_phase35_upcycle.py
    even when --compile is enabled; torch.compile is called 0 times for ArmLogprobs
    unless --eval-compile is explicitly passed, while safe CUDA batch_size > 1 stays active.
    """
    import importlib.util
    from pathlib import Path

    # 1. Source-level wiring checks.
    src_p4b = Path("tools/run_phase4b_moe.py").read_text(encoding="utf-8")
    assert "eval_batch_size = _safe_eval_batch_size(cfg, stack, device)" in src_p4b
    assert 'compile=bool(getattr(cfg, "eval_compile", False))' in src_p4b
    assert "batch_size=eval_batch_size" in src_p4b
    assert "--eval-compile" in src_p4b

    src_p35 = Path("tools/run_phase35_upcycle.py").read_text(encoding="utf-8")
    assert "eval_batch_size = phase4b._safe_eval_batch_size(p4b_cfg, stack, device)" in src_p35
    assert 'eval_compile = bool(getattr(args, "eval_compile", False))' in src_p35
    assert "eval_compile=eval_compile" in src_p35
    assert "compile=eval_compile" in src_p35
    assert "batch_size=eval_batch_size" in src_p35
    assert "--eval-compile" in src_p35

    # 2. ArmLogprobs default compile=False.
    model = _TinyWindowModel(d_model=16, n_heads=4, n_layers=1, window=8, seed=107)
    default_adapter = cl_eval.ArmLogprobs(model, block=8, device=torch.device("cpu"))
    assert default_adapter.compile is False

    # 3. Phase4bConfig + CLI parser default eval_compile=False even when --compile is passed.
    import sys

    spec = importlib.util.spec_from_file_location("run_phase4b_moe_cfg", Path("tools/run_phase4b_moe.py"))
    assert spec is not None and spec.loader is not None
    p4b = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = p4b
    spec.loader.exec_module(p4b)

    assert p4b.Phase4bConfig().eval_compile is False
    parser = p4b.build_parser()
    args_compile_only = parser.parse_args(["--arm", "B0", "--compile", "--batch-size", "8"])
    cfg_compile_only = p4b.config_from_args(args_compile_only, parser)
    assert cfg_compile_only.compile is True
    assert cfg_compile_only.eval_compile is False

    args_eval_compile = parser.parse_args(["--arm", "B0", "--compile", "--eval-compile", "--batch-size", "8"])
    cfg_eval_compile = p4b.config_from_args(args_eval_compile, parser)
    assert cfg_eval_compile.compile is True
    assert cfg_eval_compile.eval_compile is True

    # 4. Safe CUDA batch_size > 1 remains active when eval_compile=False.
    _, proto_stack = _make_proto_arm_model_and_stack(seed=109, n_experts=4)
    cuda_dev = SimpleNamespace(type="cuda")
    assert p4b._safe_eval_batch_size(cfg_compile_only, proto_stack, cuda_dev) == 8

    # 5. Zero torch.compile calls on ArmLogprobs when compile=False on CUDA-like device.
    compile_calls = 0

    def counting_compile(fn, **kwargs):
        nonlocal compile_calls
        compile_calls += 1
        return fn

    monkeypatch.setattr(torch, "compile", counting_compile)
    eager_cuda = cl_eval.ArmLogprobs(
        model, block=8, device=cuda_dev, compile=cfg_compile_only.eval_compile, batch_size=8
    )
    eager_cuda._get_forward_fn()
    assert compile_calls == 0
    assert eager_cuda._compile_active is False

    optin_cuda = cl_eval.ArmLogprobs(
        model, block=8, device=cuda_dev, compile=cfg_eval_compile.eval_compile, batch_size=8
    )
    optin_cuda._get_forward_fn()
    assert compile_calls == 1
    assert optin_cuda._compile_active is True

    # 6. run_phase35_upcycle CLI parser default eval_compile=False even when --compile is passed.
    spec35 = importlib.util.spec_from_file_location("run_phase35_upcycle_cli", Path("tools/run_phase35_upcycle.py"))
    assert spec35 is not None and spec35.loader is not None
    p35 = importlib.util.module_from_spec(spec35)
    sys.modules[spec35.name] = p35
    spec35.loader.exec_module(p35)
    parser35 = p35.build_parser()
    args35_compile = parser35.parse_args(["--mode", "cl_eval", "--compile"])
    assert args35_compile.compile is True
    assert args35_compile.eval_compile is False
    args35_eval_compile = parser35.parse_args(["--mode", "cl_eval", "--compile", "--eval-compile"])
    assert args35_eval_compile.compile is True
    assert args35_eval_compile.eval_compile is True


def test_padding_and_window_boundary_parity_nonzero_lora():
    """Varied-length slices & synth queries crossing block and sliding-window boundaries
    must match B=1 within <= 1e-5 FP32 with zero padding or window leakage.
    """
    ce_ruler._clear_ngram_cache()
    ce_ruler._clear_overlap_cache()
    model, stack = _make_proto_arm_model_and_stack(seed=141, n_experts=4)
    rng = np.random.default_rng(1414)
    stack.router.pin_proto_slot(1)

    # Window=16, block=10 => forces both cross-block carry and sliding-window eviction.
    ref_adapter = cl_eval.ArmLogprobs(model, block=10, device=torch.device("cpu"), batch_size=1)
    bat_adapter = cl_eval.ArmLogprobs(model, block=10, device=torch.device("cpu"), batch_size=4)

    # Varied lengths from shorter than 1 block (5) to > 3x window (55).
    lengths = (5, 10, 11, 16, 17, 29, 32, 55)
    items = [rng.integers(0, 256, size=L, dtype=np.uint8).tobytes() for L in lengths]
    offsets = [0, 1, 2, 5, 10, 11, 16, 20]
    ref_nlls = [
        ref_adapter.slice_nll_batch([it], start_offsets=[off], batch_size=1)[0]
        for it, off in zip(items, offsets)
    ]
    bat_nlls = bat_adapter.slice_nll_batch(items, start_offsets=offsets, batch_size=4)
    max_slice_diff = max(abs(a - b) for a, b in zip(bat_nlls, ref_nlls))
    assert max_slice_diff <= 1e-5, f"padding/window slice_nll_batch max diff={max_slice_diff}"

    # Verify evaluate_ce_sets with valid 20_000-byte disjoint slices crossing window=16 boundary.
    ce_ref_adapter = cl_eval.ArmLogprobs(model, block=256, device=torch.device("cpu"), batch_size=1)
    ce_bat_adapter = cl_eval.ArmLogprobs(model, block=256, device=torch.device("cpu"), batch_size=3)
    blob_len = ce_ruler.min_disjoint_bytes(3, 20_000)
    slices = {
        "a": rng.integers(0, 128, size=blob_len, dtype=np.uint8).tobytes(),
        "b": rng.integers(0, 128, size=blob_len, dtype=np.uint8).tobytes(),
    }
    ngram_train = rng.integers(128, 256, size=512, dtype=np.uint8).tobytes()
    ref_ce = cl_eval.evaluate_ce_sets(
        ce_ref_adapter, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len, batch_size=1
    )
    bat_ce = cl_eval.evaluate_ce_sets(
        ce_bat_adapter, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len, batch_size=3
    )
    assert abs(bat_ce["nats_per_byte"] - ref_ce["nats_per_byte"]) <= 1e-5

    # Verify varied-length synth queries crossing block=10 and window=16 boundaries.
    cards = {}
    queries = []
    for i, pad_len in enumerate((0, 3, 9, 10, 15, 22, 35, 48)):
        fid = f"pf_{i}"
        gold = f"g{i}" + ("z" * (i % 6))
        cards[fid] = SimpleNamespace(fid=fid, domain="T1", text=f"Card {i} {gold}.")
        queries.append(
            SimpleNamespace(
                qid=f"pq_{i}", fid=fid, kind="exact_span", domain="T1",
                prompt=("p" * pad_len) + "?", gold=gold,
            )
        )
    ref_synth = cl_eval.score_synth_fact_eval(ref_adapter, cards, queries, check_overlap=False, batch_size=1)
    bat_synth = cl_eval.score_synth_fact_eval(bat_adapter, cards, queries, check_overlap=False, batch_size=4)
    max_synth_diff = max(
        abs(a["nats_per_byte"] - b["nats_per_byte"])
        for a, b in zip(bat_synth["per_query"], ref_synth["per_query"])
    )
    assert max_synth_diff <= 1e-5, f"padding/window synth max diff={max_synth_diff}"


def test_unpinned_stale_singleton_stage_eval_cache_no_span_or_slice_contamination():
    """Regression for Rev T2-A-3: stale unpinned singleton _proto_idx must NOT
    read from or write to StageEvalCache during multi-doc CE or synth-fact eval.
    """
    ce_ruler._clear_ngram_cache()
    ce_ruler._clear_overlap_cache()
    model, stack = _make_proto_arm_model_and_stack(seed=131, n_experts=4)
    a_nonzero = sum(int(p.count_nonzero().item()) for n, p in stack.named_parameters() if n.endswith("_A"))
    b_nonzero = sum(int(p.count_nonzero().item()) for n, p in stack.named_parameters() if n.endswith("_B"))
    assert a_nonzero > 0 and b_nonzero > 0

    rng = np.random.default_rng(1313)
    stale_slot = 2
    ref_adapter = cl_eval.ArmLogprobs(model, block=256, device=torch.device("cpu"), batch_size=1)
    batched_adapter = cl_eval.ArmLogprobs(model, block=256, device=torch.device("cpu"), batch_size=4)

    # --- 1. Slice CE contamination check (evaluate_ce_sets) ---
    blob_len = ce_ruler.min_disjoint_bytes(3, 20_000)
    slices = {"dom": rng.integers(0, 128, size=blob_len, dtype=np.uint8).tobytes()}
    ngram_train = rng.integers(128, 256, size=1024, dtype=np.uint8).tobytes()

    # True unpinned reference (no stale _proto_idx, no cache).
    stack.router._proto_idx = None
    stack.router.clear_proto_pin()
    ref_ce = cl_eval.evaluate_ce_sets(
        ref_adapter, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len
    )

    # Populate StageEvalCache with pinned stale_slot entries.
    slice_cache = StageEvalCache()
    slice_wrapped = StageCECacheAdapter(batched_adapter, slice_cache, stack, model)
    stack.router.pin_proto_slot(stale_slot)
    pinned_ce = cl_eval.evaluate_ce_sets(
        slice_wrapped, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len
    )
    assert len(slice_cache._slice_ce) == 3
    pinned_slice_snapshot = dict(slice_cache._slice_ce)
    slice_hits_before = slice_cache.slice_hits

    # Now attach a stale UNPINNED singleton [1, 1] and score multi-doc CE.
    stack.router._proto_idx = torch.tensor([[stale_slot]], dtype=torch.long)
    stack.router.clear_proto_pin()
    assert cl_eval._stage_cache_allowed_for_multi_doc(slice_wrapped, batched_adapter, 3) is False
    assert cl_eval._stage_cache_allowed_for_multi_doc(slice_wrapped, batched_adapter, 1) is True

    stale_ce = cl_eval.evaluate_ce_sets(
        slice_wrapped, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len
    )
    slice_delta = abs(stale_ce["nats_per_byte"] - ref_ce["nats_per_byte"])
    assert slice_delta <= 1e-5, f"stale unpinned slice CE delta={slice_delta}"
    assert slice_cache.slice_hits == slice_hits_before
    assert slice_cache._slice_ce == pinned_slice_snapshot

    # Fresh empty cache must NOT be polluted by unpinned multi-doc evaluate_ce_sets.
    fresh_slice_cache = StageEvalCache()
    fresh_slice_wrapped = StageCECacheAdapter(batched_adapter, fresh_slice_cache, stack, model)
    stale_ce_fresh = cl_eval.evaluate_ce_sets(
        fresh_slice_wrapped, slices, ngram_train=ngram_train, n_slices=3, slice_bytes=20_000, max_eval_bytes=blob_len
    )
    assert len(fresh_slice_cache._slice_ce) == 0, "unpinned multi-doc evaluate_ce_sets polluted StageEvalCache"
    assert abs(stale_ce_fresh["nats_per_byte"] - ref_ce["nats_per_byte"]) <= 1e-5
    # Sanity check that pinned stale_slot actually differs from unpinned CE.
    assert abs(pinned_ce["nats_per_byte"] - ref_ce["nats_per_byte"]) > 1e-6

    # --- 2. Span CE contamination check (score_synth_fact_eval) ---
    cards = {}
    queries = []
    for i in range(12):
        fid = f"u_{i}"
        dom = ("T1", "T2", "T3")[i % 3]
        secret = f"val{i}_{int(rng.integers(10, 99))}"
        cards[fid] = SimpleNamespace(fid=fid, domain=dom, text=f"Card {i} secret {secret}.")
        queries.append(
            SimpleNamespace(qid=f"uq_{i}", fid=fid, kind="exact_span", domain=dom, prompt=f"Secret {i} " + ("p" * (i % 5)), gold=secret)
        )

    # True unpinned reference (no stale _proto_idx, no cache).
    stack.router._proto_idx = None
    stack.router.clear_proto_pin()
    ref_synth = cl_eval.score_synth_fact_eval(ref_adapter, cards, queries, check_overlap=False, batch_size=1)

    # Populate StageEvalCache with pinned stale_slot span entries.
    span_cache = StageEvalCache()
    span_wrapped = StageCECacheAdapter(batched_adapter, span_cache, stack, model)
    stack.router.pin_proto_slot(stale_slot)
    pinned_synth = cl_eval.score_synth_fact_eval(span_wrapped, cards, queries, check_overlap=False, batch_size=4)
    assert len(span_cache._span_ce) == len(queries)
    pinned_span_snapshot = dict(span_cache._span_ce)
    span_hits_before = span_cache.span_hits

    # Now attach a stale UNPINNED singleton [1, 1] and score multi-query synth facts.
    stack.router._proto_idx = torch.tensor([[stale_slot]], dtype=torch.long)
    stack.router.clear_proto_pin()
    assert cl_eval._stage_cache_allowed_for_multi_doc(span_wrapped, batched_adapter, len(queries)) is False

    stale_synth = cl_eval.score_synth_fact_eval(span_wrapped, cards, queries, check_overlap=False, batch_size=4)
    max_span_delta = max(
        abs(a["nats_per_byte"] - b["nats_per_byte"])
        for a, b in zip(stale_synth["per_query"], ref_synth["per_query"])
    )
    assert max_span_delta <= 1e-5, f"stale unpinned span CE max delta={max_span_delta}"
    assert span_cache.span_hits == span_hits_before, "stale unpinned score_synth_fact_eval read StageEvalCache"
    assert span_cache._span_ce == pinned_span_snapshot, "stale unpinned score_synth_fact_eval overwrote StageEvalCache"

    # Fresh empty cache must NOT be polluted by unpinned multi-query score_synth_fact_eval.
    fresh_span_cache = StageEvalCache()
    fresh_span_wrapped = StageCECacheAdapter(batched_adapter, fresh_span_cache, stack, model)
    stale_synth_fresh = cl_eval.score_synth_fact_eval(fresh_span_wrapped, cards, queries, check_overlap=False, batch_size=4)
    assert len(fresh_span_cache._span_ce) == 0, "unpinned multi-query score_synth_fact_eval polluted StageEvalCache"
    max_fresh_span_delta = max(
        abs(a["nats_per_byte"] - b["nats_per_byte"])
        for a, b in zip(stale_synth_fresh["per_query"], ref_synth["per_query"])
    )
    assert max_fresh_span_delta <= 1e-5
    # Sanity check that pinned stale_slot actually differs from unpinned span CE.
    assert max(
        abs(a["nats_per_byte"] - b["nats_per_byte"])
        for a, b in zip(pinned_synth["per_query"], ref_synth["per_query"])
    ) > 1e-5
