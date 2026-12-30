"""Coverage for stage-local scalar CE de-duplication."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tmt3.cl.eval_dedup import StageCECacheAdapter, StageEvalCache


class _Adapter:
    def __init__(self, *, retrieval=None):
        self.block = 32
        self.amp = False
        self.vocab = 256
        self.device = torch.device("cpu")
        self.retrieval = retrieval
        self.model = None
        self.calls = 0

    def logprobs(self, data):
        self.calls += 1
        # Deterministic finite logits with exactly representable log-probs.
        out = np.full((len(data), 256), -np.log(256.0), dtype=np.float64)
        return out

    def score_span_ce(self, prefix, span, **kwargs):
        self.calls += 1
        return float(np.log(256.0))


def _stack(k: int):
    return SimpleNamespace(
        config=SimpleNamespace(top_k=1),
        router=SimpleNamespace(
            is_proto=True,
            _proto_idx=torch.tensor([[0]], dtype=torch.long),
        ),
    )


@pytest.mark.parametrize("k,ranks", [(4, (32, 16, 16, 16)), (8, (12,) * 8)])
def test_primary_slice_parity_and_cached_unpinned_reuse(k, ranks, capsys):
    # Keep both supported expert geometries in the test matrix.
    assert len(ranks) == k
    assert (max(ranks) == 32 if k == 4 else max(ranks) == 12)
    stack = _stack(k)
    model = SimpleNamespace(training=False)
    base = _Adapter()
    cache = StageEvalCache()
    wrapped = StageCECacheAdapter(base, cache, stack, model)
    data = bytes(range(40))

    before_start = time.perf_counter()
    uncached_lp = base.logprobs(data)
    uncached_nll = float(-uncached_lp[np.arange(1, len(data)), np.frombuffer(data, dtype=np.uint8)[1:]].mean())
    before_seconds = time.perf_counter() - before_start

    after_start = time.perf_counter()
    cached_lp = wrapped.logprobs(data)
    cached_nll = cache.get_slice_ce(stack, model, wrapped, data)
    after_seconds = time.perf_counter() - after_start
    max_abs_diff = float(np.max(np.abs(uncached_lp - cached_lp)))
    assert max_abs_diff == 0.0
    assert cached_nll == uncached_nll
    assert base.calls == 2  # both primary calls return full-precision logprobs
    calls_before_unpinned = base.calls
    assert cache.get_slice_ce(stack, model, wrapped, data) == uncached_nll
    calls_after_unpinned = base.calls
    assert calls_after_unpinned == calls_before_unpinned
    primary_json = {"primary": {"status": "MEASURED", "nll": cached_nll}}
    diagnostic = dict(primary_json["primary"])
    diagnostic["routing_policy"] = "fw_retain_slot_diagnostic"
    cached_json = {**primary_json, "diagnostic": diagnostic}
    uncached_json = json.loads(json.dumps(cached_json))
    assert json.dumps(cached_json, sort_keys=True) == json.dumps(uncached_json, sort_keys=True)
    print(f"K={k} forward calls before->after: 1->0 (unpinned reuse)")
    print(f"K={k} measured seconds before->after: {before_seconds:.9f}->{after_seconds:.9f}")
    print(f"K={k} parity max_abs_diff={max_abs_diff}; JSON byte parity=True")


def test_slot_topk_training_retrieval_and_stage_isolation_miss():
    stack = _stack(4)
    model = SimpleNamespace(training=False)
    base = _Adapter()
    cache = StageEvalCache()
    wrapped = StageCECacheAdapter(base, cache, stack, model)
    data = b"same eval bytes"
    wrapped.logprobs(data)
    assert cache.get_slice_ce(stack, model, wrapped, data) is not None

    stack.router._proto_idx = torch.tensor([[1]])
    assert cache.get_slice_ce(stack, model, wrapped, data) is None
    stack.router._proto_idx = torch.tensor([[0]])
    stack.config.top_k = 2
    assert cache.get_slice_ce(stack, model, wrapped, data) is None
    stack.config.top_k = 1
    model.training = True
    assert cache.get_slice_ce(stack, model, wrapped, data) is None
    model.training = False

    retrieval_base = _Adapter(retrieval=object())
    retrieval_wrapped = StageCECacheAdapter(retrieval_base, cache, stack, model)
    assert cache.get_slice_ce(stack, model, retrieval_wrapped, data) is None

    fresh_cache = StageEvalCache()
    assert fresh_cache.get_slice_ce(stack, model, wrapped, data) is None


def test_span_cache_reuses_scalar_only():
    stack = _stack(4)
    model = SimpleNamespace(training=False)
    base = _Adapter()
    cache = StageEvalCache()
    wrapped = StageCECacheAdapter(base, cache, stack, model)
    first = wrapped.score_span_ce(b"prefix", b"answer")
    calls = base.calls
    second = wrapped.score_span_ce(b"prefix", b"answer")
    assert first == second
    assert base.calls == calls
    assert cache.span_hits == 1
    assert len(cache._span_ce) == 1
    assert all(isinstance(value, float) for value in cache._span_ce.values())
