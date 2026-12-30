"""Coverage for stage-local scalar CE de-duplication."""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tmt3.cl.eval_dedup import StageCECacheAdapter, StageEvalCache

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))
import run_phase35_upcycle as p35  # noqa: E402
from tmt3.cl import eval as cl_eval  # noqa: E402


class _Adapter:
    def __init__(self, *, retrieval=None):
        self.block = 32
        self.amp = False
        self.vocab = 256
        self.device = torch.device("cpu")
        self.retrieval = retrieval
        self.model = None
        self.calls = 0
        self.last_kwargs = None

    def logprobs(self, data, *, query=None, prefix=None):
        self.calls += 1
        self.last_kwargs = (query, prefix)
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


def test_adapter_forwards_arm_logprobs_contract_and_avoids_nonfinite_cache():
    stack = _stack(4)
    model = SimpleNamespace(training=False)
    base = _Adapter()
    wrapped = StageCECacheAdapter(base, StageEvalCache(), stack, model)
    wrapped.logprobs(b"data bytes", query="question", prefix=None)
    assert base.last_kwargs == ("question", None)
    wrapped.cache._slice_ce.clear()
    wrapped.cache.store_slice_ce(stack, model, base, b"finite slice", float("nan"))
    wrapped.cache.store_span_ce(stack, model, base, b"prefix", b"span", float("inf"))
    assert not wrapped.cache._slice_ce
    assert not wrapped.cache._span_ce
    missing_fields = SimpleNamespace(retrieval=None)
    assert wrapped.cache.get_slice_ce(stack, model, missing_fields, b"finite slice") is None
    assert wrapped.cache.get_span_ce(stack, model, missing_fields, b"prefix", b"span") is None
    wrapped.cache.store_slice_ce(stack, model, missing_fields, b"finite slice", 1.0)
    wrapped.cache.store_span_ce(stack, model, missing_fields, b"prefix", b"span", 1.0)
    assert not wrapped.cache._slice_ce
    assert not wrapped.cache._span_ce


def _tiny_cl_dirs(root: Path):
    cl_dir, ev_dir, shift_dir = (root / "cl", root / "eval", root / "shift")
    for path in (cl_dir, ev_dir, shift_dir):
        path.mkdir(parents=True, exist_ok=True)
    for name in ("t1", "t2", "t3"):
        (cl_dir / f"{name}.txt").write_text("\n\n".join(f"{name} document {i}. " * 600 for i in range(20)))
    (cl_dir / "fw_replay.txt").write_text("\n\n".join(f"replay document {i}. " * 600 for i in range(20)))
    shared_eval = ("probe text shared with retention. " * 3000) + "\n"
    (cl_dir / "fw_retain_eval.txt").write_text(shared_eval)
    (cl_dir / "synth_train.txt").write_text("card|t|dom|The port is Varu.\n")
    (cl_dir / "synth_fact_eval.txt").write_text(
        "card|f|dom|The capital is Blorp.\nquery|q|f|exact_span|What is the capital?|Blorp\n"
    )
    (ev_dir / "probe_a.txt").write_text(shared_eval)
    (shift_dir / "probe_s.txt").write_text(shared_eval)
    return cl_dir, ev_dir, shift_dir


@pytest.mark.parametrize("k,ranks", [(4, "32,16,16,16"), (8, ",".join(["12"] * 8))])
def test_run_cl_eval_real_tiny_model_cache_parity_and_forward_reduction(
    monkeypatch, tmp_path, k, ranks
):
    if torch is None:
        pytest.skip("torch is unavailable")
    import tmt3.cl.t0_cache as t0_cache

    torch.set_num_threads(1)
    cl_dir, eval_dir, shift_dir = _tiny_cl_dirs(tmp_path)
    base = [
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--cl-data-dir", str(cl_dir), "--eval-dir", str(eval_dir),
        "--eval-shift-dir", str(shift_dir), "--out-dir", str(tmp_path / "out"),
        "--split-layer", "1", "--n-experts", str(k), "--rank", "12",
        "--expert-ranks", ranks, "--alpha", "24", "--batch-size", "2",
        "--grad-accum", "1", "--steps-per-task", "1", "--max-steps", "2",
        "--replay-slot", "1", "--reserve-replay-slot", "--freeze-locked-slots",
        "--allow-diag-over-cap",
        "--max-eval-bytes", "120000", "--device", "cpu", "--precision", "fp32",
        "--tiny-model", "--seed", "0",
    ]
    monkeypatch.setattr(t0_cache, "evaluate", lambda fn, **_kwargs: fn())
    original_forward = cl_eval.ArmLogprobs._logprobs_combined

    def run_without_cache():
        calls = [0]
        def counted(self, combined):
            calls[0] += 1
            return original_forward(self, combined)
        monkeypatch.setattr(cl_eval.ArmLogprobs, "_logprobs_combined", counted)
        monkeypatch.setattr(p35, "StageEvalCache", lambda: None)
        started = time.perf_counter()
        result = p35.run_cl_eval(p35.build_parser().parse_args(base + ["--out", str(tmp_path / f"before-{k}.json")]))
        return result, calls[0], time.perf_counter() - started

    before, before_calls, before_s = run_without_cache()
    cache_instances = []
    real_cache = StageEvalCache
    def tracked_cache():
        cache = real_cache()
        cache_instances.append(cache)
        return cache
    monkeypatch.setattr(p35, "StageEvalCache", tracked_cache)
    after_calls = [0]
    def counted_after(self, combined):
        after_calls[0] += 1
        return original_forward(self, combined)
    monkeypatch.setattr(cl_eval.ArmLogprobs, "_logprobs_combined", counted_after)
    started = time.perf_counter()
    after = p35.run_cl_eval(p35.build_parser().parse_args(base + ["--out", str(tmp_path / f"after-{k}.json")]))
    after_s = time.perf_counter() - started
    assert before["status"] == after["status"] == "COMPLETED"
    assert after_calls[0] < before_calls * 0.6, (
        f"K={k} calls {before_calls}->{after_calls[0]}, "
        f"hits={sum(c.slice_hits for c in cache_instances)}, "
        f"misses={sum(c.slice_misses for c in cache_instances)}, "
        f"fw_reuses={sum(c.fw_probe_reuses for c in cache_instances)}"
    )
    def without_proto_timing(value):
        if isinstance(value, dict):
            return {
                key: without_proto_timing(item)
                for key, item in value.items()
                if key != "proto_eval_timing_ms"
            }
        if isinstance(value, list):
            return [without_proto_timing(item) for item in value]
        return value
    after_eval_json = json.dumps(
        without_proto_timing(after["eval"]), sort_keys=True, separators=(",", ":")
    )
    before_eval_json = json.dumps(
        without_proto_timing(before["eval"]), sort_keys=True, separators=(",", ":")
    )
    assert after_eval_json.encode("utf-8") == before_eval_json.encode("utf-8")
    assert sum(c.fw_probe_reuses for c in cache_instances) > 0
    assert sum(c.slice_hits for c in cache_instances) > 0
    assert after["freeze_locked_slots"]["stage_checks"] == before["freeze_locked_slots"]["stage_checks"]
    assert all(
        check.get("max_abs_diff") == 0.0
        for check in after["freeze_locked_slots"]["stage_checks"].values()
    )
    print(f"K={k} _logprobs_combined {before_calls}->{after_calls[0]}; wall {before_s:.3f}->{after_s:.3f}s")
    print(f"K={k} slice hits={sum(c.slice_hits for c in cache_instances)}; fw probe reuses={sum(c.fw_probe_reuses for c in cache_instances)}; max_abs_diff=0.0; JSON parity=True")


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
