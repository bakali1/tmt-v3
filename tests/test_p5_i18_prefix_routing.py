"""I-18 routing uses a byte prefix while scoring the entire example."""

from types import SimpleNamespace

import pytest

from test_t2_split_trunk import _case, runner, torch
from tmt3.cl import prefix_routing as prefix, t0_cache
from tmt3.cl.eval_dedup import StageEvalCache
from tmt3.core.pretrained import forward_lower_trunk


def test_prereg_and_resolution():
    argv = ["--mode", "cl_eval", "--tiny-model"]
    parser = runner.build_parser()
    args = parser.parse_args(argv)
    assert args.route_prefix_len is None
    baseline = runner._prereg_dict(args, mode="cl_eval:B2_PROTO_V2")
    # Recorded before editing 707168b7.
    assert runner.hash_payload(baseline) == (
        "1e02f3e775152b908f93fcbc2439ccba51a4626c8abf38eeed51c109a03c1dc0"
    )
    assert prefix.resolve_route_prefix_len(None, 32) == 32
    for n in (64, 1024):
        args = parser.parse_args(argv + ["--route-prefix-len", str(n)])
        assert runner._prereg_dict(args, mode="cl_eval:B2_PROTO_V2") == {
            **baseline, "route_prefix_len": n,
        }
        assert prefix.resolve_route_prefix_len(n, 32) == n
    with pytest.raises(ValueError):
        prefix.resolve_route_prefix_len(384, 1024)
    with pytest.raises(SystemExit):
        parser.parse_args(argv + ["--route-prefix-len", "384"])


def _windows():
    model, stack, _ = _case()
    ids = torch.randint(256, (2, 1024))
    ids[1, :64] = ids[0, :64]
    return model, stack, ids


def test_causal_keys_routes_and_legacy_parity():
    model, stack, ids = _windows()
    raw = ids.byte().numpy()
    with torch.no_grad():
        hidden = forward_lower_trunk(model, ids, 6)
    legacy = hidden.mean(dim=1).float()
    keys, residual = stack.frozen_split(model, ids, 6, prefix_len=None)
    assert torch.equal(residual, hidden) and torch.equal(keys, legacy)
    assert torch.equal(stack.extract_keys(model, ids, prefix_len=None), legacy)
    for i, key in enumerate(legacy):
        stack.seed_proto_centroid(i, key)
    for length in (64, 1024):
        keys, residual = stack.frozen_split(model, ids, 6, prefix_len=length)
        assert torch.equal(residual, hidden) and not residual.requires_grad
        with torch.autocast("cpu", dtype=torch.float16):
            eager = stack.extract_keys(model, ids, prefix_len=length, raw_inputs=raw)
        assert eager.dtype == torch.float32
        # Different forward shapes can change FP32 reduction rounding.
        torch.testing.assert_close(keys, eager, rtol=0, atol=1e-6)
        assert torch.equal(keys[0], keys[1]) == (length == 64)
        routes = [runner._unpinned_route_prefix(
            stack, model, row.tobytes(), device=ids.device, prefix_len=length,
        ) for row in raw]
        assert (routes[0] == routes[1]) == (length == 64)
    assert routes == stack.proto_assign(legacy, update=False).flatten().tolist()
    assert routes == [runner._unpinned_route_prefix(
        stack, model, row.tobytes(), device=ids.device,
    ) for row in raw]


@pytest.mark.parametrize("fp16", [False, True])
def test_static_lower_graph_and_causal_suffix(fp16):
    from torch._dynamo.testing import CompileCounter

    model, stack, ids = _windows()
    counter = CompileCounter()
    lower = torch.compile(
        runner._LowerTrunk(model, 6, seq_len=1024), backend=counter, fullgraph=True,
    )
    for n in (64, 1024, 64):
        keys, hidden = stack.frozen_split(
            model, ids, 6, lower_trunk=lower, lower_trunk_fp16=fp16, prefix_len=n,
        )
        assert hidden.shape[:2] == ids.shape
        assert torch.equal(hidden[0, :64], hidden[1, :64])
        assert keys.dtype == torch.float32
        assert torch.equal(keys[0], keys[1]) == (n == 64)
        with torch.autocast("cpu", dtype=torch.float16):
            eager = stack.extract_keys(model, ids, prefix_len=n, autocast_fp16=fp16)
        assert eager.dtype == torch.float32
        torch.testing.assert_close(keys, eager, rtol=0, atol=0 if fp16 else 1e-6)
    assert counter.frame_count == 1


def test_stage_cache_prefix_overrides_and_t0_isolation():
    model, stack, _ = _case()
    model.eval()
    stack.router._proto_idx = torch.tensor([[0]])
    cache = StageEvalCache(route_prefix_len=64)
    args = (stack, model, SimpleNamespace(block=256, amp=False), b"prefix")
    hashes = set()
    for value, n in enumerate((None, 64, 1024)):
        cache.store_slice_ce(*args, value, route_prefix_len=n)
        cache.store_span_ce(*args, b"span", value, route_prefix_len=n)
        key = t0_cache.Key("base", 123, "disjoint", n or 1024, "source", n)
        hashes.add(t0_cache._sha(t0_cache._encode(key)))
    assert len(hashes) == 3
    for value, n in enumerate((None, 64, 1024)):
        assert cache.get_slice_ce(*args, route_prefix_len=n) == value
        assert cache.get_span_ce(*args, b"span", route_prefix_len=n) == value
    assert cache.get_slice_ce(*args) == cache.get_span_ce(*args, b"span") == 1


def test_primary_eval_keeps_windows_and_batched_scoring():
    model, stack, ids = _windows()
    model.eval()
    short = stack.extract_keys(model, ids, prefix_len=64)
    stack.seed_proto_centroid(1, short[0])
    stack.seed_proto_centroid(0, stack.extract_keys(model, ids)[0])
    cfg = SimpleNamespace(seq_len=1024, route_prefix_len=64)
    items = [row.tobytes() for row in ids.byte().numpy()]
    assert runner.phase4b._proto_eval_policy(
        cfg, stack, model, b"".join(items), ids.device,
    ) == 1
    adapter = runner.cl_eval.ArmLogprobs(model, block=256, device=ids.device, batch_size=2)
    batched = adapter.slice_nll_batch(items, start_offsets=[1, 1], batch_size=2)
    serial = adapter.slice_nll_batch(items, start_offsets=[1, 1], batch_size=1)
    assert batched == pytest.approx(serial)
    assert batched[0] != batched[1]


def test_calibration_slices_after_window_sampling(tmp_path):
    model, stack, ids = _windows()
    raw = ids.byte().numpy().tobytes()
    (tmp_path / "coding.txt").write_bytes(raw)
    calib = runner.p35_calib
    windows = calib.sample_windows(raw, 3, 1024, 17)
    expected = stack.extract_keys(model, torch.tensor(windows).long(), prefix_len=64)
    bundle = calib.compute_phase35_l6_mean(
        model, tmp_path, files=["coding.txt"], n_windows_per_file=3, seed=17,
        seq_len=1024, prefix_len=64,
    )
    torch.testing.assert_close(torch.tensor(bundle["proto_mean"]), expected.mean(0))
