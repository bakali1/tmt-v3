"""Independent T0 parity check from the repo root with CPU torch on PYTHONPATH.

    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PYTHONPATH=src:tools:tests:$TMT_TORCH_SITE
    d=$(mktemp -d)
    mkdir "$d/tools"
    git show 7e2deb4245d105be65e73d1e2b018c53d2126f6a:tools/run_phase35_upcycle.py > "$d/tools/run_phase35_upcycle.py"
    PYTHONPATH="$d/tools:$PYTHONPATH" python tests/test_t0_cache.py "$d/run" "$d/base"
    export TMT_T0_CACHE_DIR="$d/cache"
    python tests/test_t0_cache.py "$d/run" "$d/cold"
    python tests/test_t0_cache.py "$d/run" "$d/warm"
    cmp "$d/base" "$d/cold" && cmp "$d/base" "$d/warm"

Each invocation prints the runner's perf_counter T0 stage seconds. Only the
routing stopwatch is excluded from T0 comparison. No training steps run.
"""
import json
import sys
from pathlib import Path


def benchmark(root, *, centered=True):
    from test_phase35_upcycle import _make_fake_cl_dirs, _make_fake_upcycle_dir, p35, torch

    torch.set_num_threads(1)
    cl, ev, shift = _make_fake_cl_dirs(root)
    for i, path in enumerate([cl / f"t{k}.txt" for k in (1, 2, 3)] +
                             [cl / "fw_retain_eval.txt", ev / "probe_a.txt", shift / "probe_s.txt"]):
        head = "".join(f"h{i}r{j:05d}x " for j in range(13000)).encode()[:128000]
        tail = "".join(f"e{i}r{j:05d}x " for j in range(13000)).encode()[:128000]
        path.write_bytes((head + b"\n\n" if i < 3 else b"") + tail)
    args = p35.build_parser().parse_args([
        "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
        "--data-dir", str(_make_fake_upcycle_dir(root)), "--cl-data-dir", str(cl),
        "--eval-dir", str(ev), "--eval-shift-dir", str(shift), "--out-dir", str(root),
        "--split-layer", "1", "--rank", "16", "--alpha", "32", "--expert-ranks", "32,16,16,16",
        "--sim-threshold", "0.20",
        *(["--centered-l6-proto", "--proto-mean-source", "cl_train",] if centered else []),
        "--seed", "0", "--batch-size", "8", "--grad-accum", "1", "--steps-per-task", "600",
        "--freeze-locked-slots", "--reserve-replay-slot", "--exclude-replay-slots-from-freeze",
        "--allow-diag-over-cap", "--max-steps", "0", "--max-eval-bytes", "128000",
        "--device", "cpu", "--precision", "fp32", "--tiny-model",
    ])
    result = p35.run_cl_eval(args)
    point = result["eval"]["T0"]
    print(result["evaluation"]["stages"]["T0"], flush=True)
    point.pop("proto_eval_timing_ms")
    for group in [point, point["unpinned_per_query"]]:
        for name, entry in group.items():
            assert entry.get("status", "MEASURED") == "MEASURED", (name, entry)
    return json.dumps([point, result["derived"], torch.get_rng_state().tolist()], sort_keys=True)


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(benchmark(Path(sys.argv[1])))


def test_strict_key_and_immutable_publication(tmp_path):
    import pytest
    from tmt3.cl import t0_cache as cache

    path = tmp_path / "entry"
    key = cache.Key("anchor", 128000, "disjoint", 32, "source")
    snapshot = {"point": {"scores": [1.2345678901234567]}}
    cache.publish(path, key, "inputs", snapshot)
    cache.read(path, key, "inputs")["point"]["scores"].clear()
    assert cache.read(path, key, "inputs") == snapshot
    for field, value in zip(key._fields, ["other", 128001, "legacy", 33, "new"]):
        assert cache.read(path, key._replace(**{field: value}), "inputs") is None
    assert cache.read(path, key, "other") is None
    with pytest.raises(FileExistsError):
        cache.publish(path, key, "inputs", {})
    assert cache.read(path, key, "inputs") == snapshot
    path.write_bytes(path.read_bytes()[:-2])
    assert cache.read(path, key, "inputs") is None


def test_source_content_changes_hash(tmp_path):
    from tmt3.cl import t0_cache as cache

    source = tmp_path / "src/tmt3/cl/eval.py"
    source.parent.mkdir(parents=True)
    source.write_text("a")
    before = cache.code_hash(tmp_path)
    source.write_text("b")
    assert cache.code_hash(tmp_path) != before


def test_real_t0_cold_warm(tmp_path, monkeypatch):
    import pytest
    from test_phase35_upcycle import p35, torch

    if torch is None:
        pytest.skip("requires torch")
    directory = tmp_path / "cache"
    monkeypatch.setenv("TMT_T0_CACHE_DIR", str(directory))
    from tmt3.cl import t0_cache as cache

    captured = {}
    original_fingerprint = cache.fingerprint

    def capture(**kwargs):
        captured.update(kwargs)
        return original_fingerprint(**kwargs)

    monkeypatch.setattr(cache, "fingerprint", capture)
    cold = benchmark(tmp_path)
    entry, = directory.glob("*.json")
    original = entry.read_bytes()
    def logits():
        adapter = p35.cl_eval.ArmLogprobs(captured["model"], block=256, device=captured["device"])
        adapter._caches = [None] * len(captured["model"].blocks)
        with torch.no_grad():
            return adapter._forward(torch.arange(32)[None])

    cold_logits = logits()
    cold_stack = captured["stack"]
    cold_keys = cold_stack._key_cache.copy()

    def unexpected(*args, **kwargs):
        pytest.fail("recomputed T0")

    monkeypatch.setattr(p35.phase4b, "evaluate_stage_moe", unexpected)
    assert benchmark(tmp_path) == cold
    assert entry.read_bytes() == original
    assert torch.equal(logits(), cold_logits)
    warm_stack = captured["stack"]
    assert cold_keys and list(cold_keys) == list(warm_stack._key_cache)
    for key, value in cold_keys.items():
        assert torch.equal(value, warm_stack._key_cache[key])
    assert torch.equal(cold_stack.router._proto_idx, warm_stack.router._proto_idx)
    for name, value in cold_stack.state_dict().items():
        assert torch.equal(value, warm_stack.state_dict()[name])

    guard = original_fingerprint(**captured)
    for name, value in [
        ("train", b"altered training"), ("ngram", b"altered baseline"),
        ("ruler_version", 3), ("n_slices", 5), ("arm", "B0"),
    ]:
        assert original_fingerprint(**{**captured, name: value}) != guard
    for getter in ("flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled",
                   "cudnn_sdp_enabled", "fp16_bf16_reduction_math_sdp_allowed"):
        with monkeypatch.context() as m:
            enabled = getattr(torch.backends.cuda, getter)()
            m.setattr(torch.backends.cuda, getter, lambda: not enabled)
            assert original_fingerprint(**captured) != guard
    if hasattr(torch._C, "_get_sdp_priority_order"):
        with monkeypatch.context() as m:
            order = torch._C._get_sdp_priority_order()
            m.setattr(torch._C, "_get_sdp_priority_order", lambda: order[::-1])
            assert original_fingerprint(**captured) != guard

    corpus = captured["corpus"]
    with monkeypatch.context() as m:
        m.setattr(corpus, "task_eval_bytes", lambda task: b"other")
        assert original_fingerprint(**captured) != guard
        m.undo()
        m.setattr(corpus, "synth_eval_queries", [])
        assert original_fingerprint(**captured) != guard
    probe = captured["cfg"].eval_dir_path / "probe_a.txt"
    original_probe = probe.read_bytes()
    probe.write_bytes(b"x" + original_probe[1:])
    assert original_fingerprint(**captured) != guard
    probe.write_bytes(original_probe)
    assert original_fingerprint(**captured) == guard
    captured["stack"].router.proto_mean.add_(1)
    assert original_fingerprint(**captured) != guard


def test_cpu_flash_change_recomputes_exact_uncached_t0(tmp_path, monkeypatch):
    from unittest.mock import patch

    import pytest
    from test_phase35_upcycle import p35, torch

    if torch is None:
        pytest.skip("requires torch")
    cuda = torch.backends.cuda
    initial = cuda.flash_sdp_enabled()
    directory = tmp_path / "cache"
    monkeypatch.setenv("TMT_T0_CACHE_DIR", str(directory))
    try:
        cuda.enable_flash_sdp(True)
        benchmark(tmp_path, centered=False)
        entry, = directory.glob("*.json")
        original = entry.read_bytes()
        cuda.enable_flash_sdp(False)
        with patch.object(p35.phase4b, "evaluate_stage_moe",
                          wraps=p35.phase4b.evaluate_stage_moe) as score:
            changed = benchmark(tmp_path, centered=False)
            score.assert_called_once()
        assert entry.read_bytes() == original
        monkeypatch.delenv("TMT_T0_CACHE_DIR")
        assert changed == benchmark(tmp_path, centered=False)
    finally:
        cuda.enable_flash_sdp(initial)
