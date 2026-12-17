"""Gate for the SM75 kernel microbenchmark + hardware probe + embedder lock.

CPU-size only and fast: the reference-scale benchmark is a tool run, not a test.
torch is not a repo dependency - these tests run when torch is importable (or
$TMT_TORCH_SITE points at an offline torch site-packages) and skip otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import bench_kernel  # noqa: E402
import check_embedder  # noqa: E402

TORCH = bench_kernel.load_torch()
requires_torch = pytest.mark.skipif(
    TORCH is None,
    reason="torch not importable; set TMT_TORCH_SITE to an offline torch site-packages",
)


def _run_small_bench():
    return bench_kernel.run_bench(
        shape=bench_kernel.SMALL_SHAPE, repeats=2, dtype="float32"
    )


# ---------------------------------------------------------------------------
# Kernel bench: JSON shape + parity detection
# ---------------------------------------------------------------------------


@requires_torch
def test_cpu_proxy_arms_produce_complete_json():
    bench = _run_small_bench()
    arms = bench["arms"]
    for name in bench_kernel.CANONICAL_ARMS:
        assert name in arms, f"canonical arm {name} missing"
    assert bench_kernel.PROXY_ARM in arms
    for name, arm in arms.items():
        # every field present for every arm, PENDING included (never omitted)
        for field in ("status", "tok_per_s", "parity_rel_err", "parity_pass", "reason"):
            assert field in arm, f"{name} lacks {field}"
        if arm["status"] == "MEASURED":
            assert arm["tok_per_s"] > 0
            assert arm["parity_rel_err"] is not None
        else:
            assert arm["status"] == "PENDING"
            assert arm["tok_per_s"] is None
            assert arm["reason"], f"PENDING arm {name} must record why"
    # the shape is documented in the JSON itself
    assert bench["shapes"]["d_model"] == bench_kernel.SMALL_SHAPE["d_model"]
    assert bench["parity_tolerance"] == bench_kernel.PARITY_TOL


@requires_torch
def test_broken_kernel_arm_detected_by_parity():
    inputs = bench_kernel.make_inputs(bench_kernel.SMALL_SHAPE, seed=0)
    ref = bench_kernel.reference_delta(
        inputs["q"], inputs["k"], inputs["v"], inputs["beta"]
    )
    good = bench_kernel.chunkwise_delta(
        inputs["q"], inputs["k"], inputs["v"], inputs["beta"],
        chunk=bench_kernel.SMALL_SHAPE["chunk"],
    )
    broken = bench_kernel.chunkwise_delta(
        inputs["q"], inputs["k"], inputs["v"], inputs["beta"],
        chunk=bench_kernel.SMALL_SHAPE["chunk"], broken_scale=1.5,
    )
    good_err = bench_kernel.parity_rel_err(good, ref)
    broken_err = bench_kernel.parity_rel_err(broken, ref)
    assert good_err <= bench_kernel.PARITY_TOL
    assert broken_err > bench_kernel.PARITY_TOL, (
        f"parity check failed to detect a wrong-scale delta ({broken_err})"
    )


@requires_torch
def test_flip_verdict_is_pending_and_proxy_never_flips():
    bench = _run_small_bench()
    flip = bench["flip_rule"]
    assert flip["final_verdict"] == "PENDING(T4)"
    assert flip["does_cpu_proxy_flip_default"] is False
    # even a dramatic CPU proxy ratio must not flip the default by itself
    fake = json.loads(json.dumps(bench))
    fake["arms"][bench_kernel.PROXY_ARM]["tok_per_s"] = (
        fake["arms"]["sdpa_sliding_window"]["tok_per_s"] / 10.0
    )
    flip = bench_kernel.flip_verdict(fake)
    assert flip["cpu_proxy"]["would_flip_if_t4_matched_cpu"] is True
    assert flip["final_verdict"] == "PENDING(T4)"
    assert flip["does_cpu_proxy_flip_default"] is False


def test_written_kernel_bench_artifact_if_present():
    path = REPO_ROOT / "results" / "kernel_bench.json"
    if not path.is_file():
        pytest.skip("results/kernel_bench.json not written in this checkout")
    bench = json.loads(path.read_text(encoding="utf-8"))
    for name in bench_kernel.CANONICAL_ARMS:
        assert name in bench["arms"]
        for field in ("status", "tok_per_s", "parity_rel_err"):
            assert field in bench["arms"][name]
    assert bench["flip_rule"]["final_verdict"] == "PENDING(T4)"
    assert bench["t4_fields"]["status"] == "PENDING"
    assert "T4" in bench["flip_rule"]["final_verdict"]


# ---------------------------------------------------------------------------
# Embedder lock: <=128 wordpieces enforced
# ---------------------------------------------------------------------------


def test_embedder_rejects_more_than_128_wordpieces():
    tokenizer = check_embedder.WhitespaceTokenizer()
    at_cap = " ".join(["token"] * check_embedder.MAX_WORDPIECES)
    over_cap = at_cap + " extra"
    assert len(check_embedder.enforce_max_wordpieces(at_cap, tokenizer)) == 128
    with pytest.raises(check_embedder.EmbedderInputTooLong):
        check_embedder.enforce_max_wordpieces(over_cap, tokenizer)


def test_embedder_rejects_over_cap_with_real_wordpiece_tokenizer():
    dirs = check_embedder.find_model_dirs()
    if not dirs:
        pytest.skip("no offline all-MiniLM copy; set TMT_EMBEDDER_DIR")
    tokenizer = check_embedder.WordPieceTokenizer.from_model_dir(dirs[0])
    long_text = "word " * 129  # 129 wordpieces, one per word
    assert check_embedder.count_wordpieces(long_text, tokenizer) == 129
    with pytest.raises(check_embedder.EmbedderInputTooLong):
        check_embedder.enforce_max_wordpieces(long_text, tokenizer)
    ok_text = "word " * 128
    assert len(check_embedder.enforce_max_wordpieces(ok_text, tokenizer)) == 128


# ---------------------------------------------------------------------------
# Hardware probe artefact
# ---------------------------------------------------------------------------


def test_mx150_profile_pin_rule():
    import probe_hardware

    assert probe_hardware.pin_mx150_profile(4096) == "mx150-4gb"
    assert probe_hardware.pin_mx150_profile(2048) == "mx150-2gb"
    assert probe_hardware.pin_mx150_profile(0) == "mx150-2gb"


def test_hardware_profile_pins_exactly_one_mx150_profile():
    path = REPO_ROOT / "results" / "hardware_profile.json"
    if not path.is_file():
        pytest.skip("results/hardware_profile.json not written in this checkout")
    profile = json.loads(path.read_text(encoding="utf-8"))
    mx150 = profile["devices"]["mx150"]
    if mx150["status"] != "MEASURED":
        pytest.skip(f"ssh MX150 data is {mx150['status']}: {mx150.get('reason')}")
    mx150_profiles = [
        name for name in profile["precision_profiles"] if name.startswith("mx150")
    ]
    assert mx150_profiles == [mx150["pinned_profile"]]
    assert mx150["pinned_profile"] in ("mx150-4gb", "mx150-2gb")
    assert mx150["memory_total_mib"] >= 0
    # the T4 profile is recorded even when the GPU is not here
    assert profile["precision_profiles"]["t4"]["precision"] == "fp16-amp"
    assert profile["precision_profiles"]["t4"]["status"] == "PENDING(T4)"
    assert profile["precision_profiles"]["cpu"]["precision"] == "fp32"


# ---------------------------------------------------------------------------
# SM75 verdict path: fixes found by the first real T4 run
# ---------------------------------------------------------------------------


@requires_torch
def test_fla_arm_passes_unit_scale(monkeypatch):
    """The FLA kernel defaults to 1/sqrt(d) score scaling; the bench reference is
    unscaled, so the arm must pass scale=1.0 (T4: 0.888 -> 5.1e-4 parity error)."""
    import types

    calls = []

    def fake_chunk_delta_rule(q, k, v, beta, **kw):
        calls.append(kw)
        return q.clone(), None

    fla_mod = types.ModuleType("fla")
    ops = types.ModuleType("fla.ops")
    dr = types.ModuleType("fla.ops.delta_rule")
    dr.chunk_delta_rule = fake_chunk_delta_rule
    ops.delta_rule = dr
    fla_mod.ops = ops
    monkeypatch.setitem(sys.modules, "fla", fla_mod)
    monkeypatch.setitem(sys.modules, "fla.ops", ops)
    monkeypatch.setitem(sys.modules, "fla.ops.delta_rule", dr)

    inputs = bench_kernel.make_inputs(bench_kernel.SMALL_SHAPE, seed=0)
    arm = bench_kernel._fla_arm(bench_kernel.SMALL_SHAPE, inputs)
    assert calls, f"FLA arm never called the kernel: {arm.get('reason')}"
    assert calls[0].get("scale") == 1.0, (
        "FLA arm must pass scale=1.0: the bench reference is unscaled while FLA "
        "defaults to 1/sqrt(d)"
    )


def test_flip_verdict_on_sm75_decides():
    """When sm75 is available the flip rule must actually decide, not stay PENDING."""

    def mk(window, fla_status, fla_speed):
        return {
            "hardware": {"sm75_available": True},
            "arms": {
                "chunkwise_delta_fla_triton": {
                    "status": fla_status, "tok_per_s": fla_speed, "reason": None,
                },
                "sdpa_sliding_window": {"tok_per_s": window},
                bench_kernel.PROXY_ARM: {"tok_per_s": fla_speed or 1.0},
            },
        }

    flip = bench_kernel.flip_verdict(mk(1_100_000.0, "MEASURED", 330_000.0))
    assert flip["final_verdict"].startswith("FLIP")
    assert flip["sm75_window_over_chunkwise_slowdown_factor"] > bench_kernel.FLIP_SLOWDOWN

    flip = bench_kernel.flip_verdict(mk(500_000.0, "MEASURED", 330_000.0))
    assert flip["final_verdict"].startswith("KEEP")

    flip = bench_kernel.flip_verdict(mk(500_000.0, "PENDING", None))
    assert flip["final_verdict"].startswith("FLIP")
