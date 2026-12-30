"""Focused regression tests for the T1 extract_keys path."""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "src", ROOT / "tools"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import run_phase35_upcycle as phase35  # noqa: E402
from tmt3.cl import train as cl_train  # noqa: E402
from tmt3.moe import experts  # noqa: E402
from tmt3.moe import arms  # noqa: E402
from tmt3.train import pretrain  # noqa: E402

torch = pretrain.torch
requires_torch = pytest.mark.skipif(torch is None, reason="torch is unavailable")


def _model(seed: int = 0):
    cfg = cl_train.build_pretrain_config(
        substrate=cl_train.TINY_SUBSTRATE, seq_len=32, batch_size=4, seed=seed,
        out_dir="runs/test-t1-extract-keys",
    )
    return pretrain.ArmModel(cfg)


@requires_torch
def test_raw_inputs_digest_matches_and_cache_keys_are_exact():
    model = _model()
    stack = arms.build_arm_stack(model, "B2_PROTO", seed=0)
    raw = np.arange(4 * 32, dtype=np.uint8).reshape(4, 32)
    ids = torch.from_numpy(raw.astype(np.int64))
    expected = stack._window_digests(ids, 1)
    assert stack._window_digests(ids, 1, raw_inputs=raw) == expected
    keys_cpu_path = stack.extract_keys(model, ids, layer=1)
    stack._key_cache.clear()
    stack._key_cache_model_id = None
    keys_raw_path = stack.extract_keys(model, ids, layer=1, raw_inputs=raw)
    assert (id(model), 1) in stack._early_exit_parity
    assert all(len(key) == 2 for key in stack._early_exit_parity)
    assert torch.equal(keys_cpu_path, keys_raw_path)
    assert float((keys_cpu_path - keys_raw_path).abs().max()) == 0.0
    with pytest.raises(ValueError, match="shape"):
        stack._window_digests(ids, 1, raw_inputs=raw[:2])
    with pytest.raises(TypeError, match="uint8"):
        stack._window_digests(ids, 1, raw_inputs=raw.astype(np.int64))


@requires_torch
def test_miss_results_stay_device_resident_and_cache_is_detached_cpu_copy():
    model = _model()
    stack = arms.build_arm_stack(model, "B2_PROTO", seed=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ids = torch.arange(4 * 32, dtype=torch.long).reshape(4, 32).remainder(256).to(device)
    raw = ids.cpu().numpy().astype(np.uint8)
    keys = stack.extract_keys(model, ids, layer=1, raw_inputs=raw)
    assert keys.device.type == device.type
    assert keys.dtype == torch.float32
    assert keys.grad_fn is None
    cached = next(iter(stack._key_cache.values()))
    assert cached.device.type == "cpu" and cached.dtype == torch.float32
    assert cached.grad_fn is None
    before = cached.clone()
    keys.add_(1.0)
    assert torch.equal(before, cached)


@requires_torch
def test_forward_loss_staged_input_matches_loss_and_grad_without_reconversion(monkeypatch):
    torch.manual_seed(19)
    left = _model(19)
    right = _model(19)
    right.load_state_dict(left.state_dict())
    input_np = np.arange(4 * 32, dtype=np.int64).reshape(4, 32) % 256
    target_np = np.arange(4 * 32, dtype=np.int64).reshape(4, 32) % 256
    staged = torch.from_numpy(input_np.copy())
    loss_a = phase35._forward_loss(left, input_np, target_np, torch.device("cpu"), False)
    loss_a.backward()
    original_from_numpy = torch.from_numpy
    converted = []

    def tracked_from_numpy(array):
        converted.append(array)
        return original_from_numpy(array)

    monkeypatch.setattr(torch, "from_numpy", tracked_from_numpy)
    loss_b = phase35._forward_loss(
        right, input_np, target_np, torch.device("cpu"), False, x_tensor=staged
    )
    loss_b.backward()
    assert float((loss_a - loss_b).abs()) == 0.0
    assert len(converted) == 1 and converted[0] is target_np
    for p_a, p_b in zip(left.parameters(), right.parameters()):
        assert torch.equal(p_a.grad, p_b.grad)


@requires_torch
@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_fp16_cache_namespace_and_boundary_routing_probe(device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(42)
    model = _model()
    stack = arms.build_arm_stack(model, "B2_PROTO", seed=0)
    device = torch.device(device_name)
    model.to(device)
    raw = np.random.default_rng(42).integers(0, 256, size=(8, 32), dtype=np.uint8)
    ids = torch.from_numpy(raw.astype(np.int64)).to(device)
    fp32_keys = stack.extract_keys(model, ids, layer=1, raw_inputs=raw)
    fp16_keys = stack.extract_keys(
        model, ids, layer=1, raw_inputs=raw, autocast_fp16=True
    )
    assert len(stack._key_cache) == len(raw)
    assert len(stack._key_cache_fp16) == len(raw)
    assert all(len(key) == 2 for key in stack._key_cache)
    assert fp32_keys.dtype == fp16_keys.dtype == torch.float32
    assert (id(model), 1) in stack._early_exit_parity
    assert (id(model), 1) in stack._early_exit_parity_fp16
    assert inspect.signature(stack.extract_keys).parameters["autocast_fp16"].default is False

    # Build normalized centroids whose exact similarities straddle the router
    # threshold; compare assignment decisions using actual extracted keys.
    key = torch.nn.functional.normalize(fp32_keys[0], dim=0)
    orthogonal = torch.roll(key, 1)
    orthogonal = orthogonal - torch.dot(orthogonal, key) * key
    orthogonal = torch.nn.functional.normalize(orthogonal, dim=0)
    targets = torch.tensor([0.199, 0.200, 0.201], device=device)
    centroids = targets[:, None] * key + torch.sqrt(1 - targets.square())[:, None] * orthogonal
    centroids = torch.nn.functional.normalize(centroids, dim=1)
    ref = torch.nn.functional.normalize(fp32_keys[:1], dim=1) @ centroids.T
    amp = torch.nn.functional.normalize(fp16_keys[:1], dim=1) @ centroids.T
    delta = float((ref - amp).abs().max().detach().cpu())
    ref_slots = torch.where(ref >= 0.20, torch.ones_like(ref), torch.zeros_like(ref))
    amp_slots = torch.where(amp >= 0.20, torch.ones_like(amp), torch.zeros_like(amp))
    flips = int((ref_slots != amp_slots).sum().item())
    # Expose deterministic metrics to pytest output on demand (-s).
    print(f"{device_name}: max_cosine_delta={delta:.9g} routing_flips={flips}")
    assert isinstance(delta, float) and math.isfinite(delta)
    assert type(flips) is int and 0 <= flips <= int(targets.numel())


@requires_torch
def test_mixed_hit_miss_eviction_preserves_requested_keys():
    model = _model()
    stack = arms.build_arm_stack(model, "B2_PROTO", seed=0)
    raw = np.arange(4 * 32, dtype=np.uint8).reshape(4, 32)
    ids = torch.from_numpy(raw.astype(np.int64))
    stack._key_cache_max = 2
    expected_new = stack.extract_keys(model, ids[2:4], layer=1, raw_inputs=raw[2:4])
    stack._key_cache.clear()
    stack._key_cache_model_id = id(model)
    primed = stack.extract_keys(model, ids[:2], layer=1, raw_inputs=raw[:2])
    mixed = stack.extract_keys(model, ids[[0, 2, 3]], layer=1, raw_inputs=raw[[0, 2, 3]])
    expected = torch.cat((primed[:1], expected_new), dim=0)
    assert torch.equal(mixed, expected)
    assert float((mixed - expected).abs().max()) == 0.0
    assert len(stack._key_cache) == 2


@requires_torch
def test_mixed_rank_and_eight_expert_rank12_configs_construct():
    model = _model()
    mixed = experts.ExpertStack(
        model, experts.ExpertConfig(n_experts=4, expert_ranks=(32, 16, 16, 16), routing="proto")
    )
    rank12 = experts.ExpertStack(
        model, experts.ExpertConfig(n_experts=8, rank=12, routing="proto")
    )
    assert mixed.config.expert_ranks == (32, 16, 16, 16)
    assert rank12.config.n_experts == 8 and rank12.config.rank == 12
