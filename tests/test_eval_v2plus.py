"""Tests for the pure-Python eval_v2+ specification builder (no torch needed)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_builder():
    path = ROOT / "tools" / "build_eval_v2plus.py"
    spec = importlib.util.spec_from_file_location("build_eval_v2plus", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_eval_v2plus"] = module
    spec.loader.exec_module(module)
    return module


b = _load_builder()


def _blob(seed: int, label: str, size: int) -> bytes:
    digest = hashlib.sha256(f"eval_v2plus-test:{seed}:{label}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return rng.randbytes(int(size))


@pytest.fixture(scope="module")
def built():
    layout = b.plan_domain_layout()
    train = {"train_0": _blob(901, "train", 150_000)}
    domains = {"T1": _blob(902, "T1", layout.total_bytes)}
    manifest = b.build_manifest(train, domains, seed=0)
    return {
        "layout": layout,
        "train": train,
        "domains": domains,
        "manifest": manifest,
    }


def test_n16_n32_slice_counts_and_byte_math(built):
    manifest = built["manifest"]
    blob = built["domains"]["T1"]
    layout = built["layout"]
    assert layout.slice_bytes == 20_000
    assert layout.window_bytes == 20_001
    assert b.min_disjoint_bytes(16, 20_000) == 340_016
    assert b.min_disjoint_bytes(32, 20_000) == 660_032
    assert layout.total_bytes == 1_400_068

    ce = manifest["suites"]["ce"]
    assert set(ce) == {"n16", "n32"}
    for n, expected_scored, expected_min in (
        (16, 320_000, 340_016),
        (32, 640_000, 660_032),
    ):
        suite = ce[f"n{n}"]
        assert suite["n_slices"] == n
        assert suite["slice_bytes"] == 20_000
        assert suite["window_bytes"] == 20_001
        assert suite["scored_bytes_per_domain"] == expected_scored
        assert suite["min_blob_bytes_per_domain"] == expected_min
        domain = suite["per_domain"]["T1"]
        slices = domain["slices"]
        assert len(slices) == n
        assert domain["scored_bytes"] == expected_scored
        assert domain["region"]["bytes"] == expected_min
        base = layout.ce_regions[n][0]
        score_bytes = 0
        for i, s in enumerate(slices):
            assert s["slice_index"] == i
            assert s["start"] == base + i * 20_001
            assert s["end"] == s["start"] + 20_001
            assert s["length"] == 20_001
            assert s["context_bytes"] == 1
            assert s["scored_bytes"] == 20_000
            assert s["sha256"] == hashlib.sha256(
                blob[s["start"] : s["end"]]
            ).hexdigest()
            score_bytes += s["scored_bytes"]
        assert score_bytes == expected_scored
        # Expected SE reduction vs n=6 and n=8 under sqrt(n) scaling.
        for base_n in (6, 8):
            red = suite["expected_se_reduction"][f"vs_n{base_n}"]
            assert red["se_ratio"] == pytest.approx(math.sqrt(base_n / n))
            assert red["se_reduction_fraction"] == pytest.approx(
                1.0 - math.sqrt(base_n / n)
            )


def test_disjoint_spans_global(built):
    manifest = built["manifest"]
    blob = built["domains"]["T1"]
    blob_sha = hashlib.sha256(blob).hexdigest()
    spans = []
    for n in (16, 32):
        for s in manifest["suites"]["ce"][f"n{n}"]["per_domain"]["T1"]["slices"]:
            spans.append((s["start"], s["end"], s["unit_id"]))
    routing = manifest["suites"]["routing_stress"]["per_domain"]["T1"]
    for u in routing["units"]:
        spans.append((u["start"], u["end"], u["unit_id"]))
    assert manifest["sources"]["domains"]["T1"]["sha256"] == blob_sha
    assert len(spans) == 16 + 32 + 20
    ordered = sorted(spans)
    for prev, cur in zip(ordered, ordered[1:]):
        assert prev[1] <= cur[0], f"spans overlap: {prev} vs {cur}"
    for start, end, _ in spans:
        assert 0 <= start < end <= len(blob)
    audit = manifest["overlap_audit"]
    assert audit["zero_overlap"] is True
    assert audit["exact_against_train"] == 0
    assert audit["partial_against_train"] == 0
    assert audit["exact_between_slices"] == 0
    assert audit["partial_between_slices"] == 0
    assert audit["span_overlaps"] == 0
    # E49 slices are also included in the audited held-out count.
    assert audit["n_held_out_slices"] == 16 + 32 + 20 + 4


def test_routing_stress_prefix_coverage_and_hashes(built):
    manifest = built["manifest"]
    blob = built["domains"]["T1"]
    suite = manifest["suites"]["routing_stress"]
    assert suite["prefix_lens"] == [64, 128, 256, 512, 1024]
    assert suite["slices_per_prefix"] == 4
    assert suite["slice_bytes"] == 20_000
    assert suite["window_bytes"] == 20_001
    assert suite["scored_bytes_per_unit"] == 20_000
    for key in (
        "slot_confusion",
        "abstention_rate",
        "coverage",
        "accuracy",
        "selective_accuracy",
        "purity_non_abstain",
        "per_expected_recall",
    ):
        assert key in suite["confusion_matrix"]["metrics"]
    assert "abstain" in suite["confusion_matrix"]["columns"]

    units = suite["per_domain"]["T1"]["units"]
    assert len(units) == 5 * 4 == 20
    by_prefix = {}
    starts = set()
    for u in units:
        by_prefix.setdefault(u["prefix_len"], []).append(u)
        assert u["prefix_len"] in (64, 128, 256, 512, 1024)
        assert u["length"] == 20_001
        assert u["scored_bytes"] == 20_000
        assert u["start"] not in starts
        starts.add(u["start"])
        data = blob[u["start"] : u["end"]]
        assert u["slice_sha256"] == hashlib.sha256(data).hexdigest()
        assert u["prefix_sha256"] == hashlib.sha256(
            data[: u["prefix_len"]]
        ).hexdigest()
        assert u["prefix_len"] <= u["length"]
    assert sorted(by_prefix) == [64, 128, 256, 512, 1024]
    for prefix_len in (64, 128, 256, 512, 1024):
        assert len(by_prefix[prefix_len]) == 4


def test_insufficient_domain_blob_rejected():
    layout = b.plan_domain_layout()
    train = {"train_0": _blob(3, "tiny-train", 4_096)}
    short = {"T1": _blob(4, "short-domain", layout.total_bytes - 1)}
    with pytest.raises(b.LayoutError, match=str(layout.total_bytes)):
        b.build_manifest(train, short, seed=0)


def test_empty_train_blob_rejected():
    layout = b.plan_domain_layout()
    domain = {"T1": _blob(30, "empty-train-domain", layout.total_bytes)}
    with pytest.raises(ValueError, match="must not be empty"):
        b.build_manifest({"train_0": b""}, domain, seed=0)


def test_overlap_exact_against_train_and_between_slices_rejected():
    layout = b.plan_domain_layout()
    domain = _blob(5, "exact-domain", layout.total_bytes)
    with pytest.raises(b.OverlapError, match="exact overlap.*train"):
        b.build_manifest({"train_0": domain}, {"T1": domain}, seed=0)

    data = _blob(6, "dupe", 640)
    recs = [
        b.HeldOutSlice("s1", "d1", "u1", "src1", 0, len(data), data),
        b.HeldOutSlice("s2", "d2", "u2", "src2", 0, len(data), data),
    ]
    with pytest.raises(b.OverlapError, match="exact duplicate"):
        b.audit_overlaps(recs, {"train_0": _blob(7, "train", 2_048)})


def test_overlap_partial_against_train_rejected():
    layout = b.plan_domain_layout()
    domain = _blob(8, "partial-domain", layout.total_bytes)
    # Slice ce.n16.T1.s00 starts at offset 0; embed its first 128-byte
    # boundary anchor in the training blob.
    train_blob = _blob(9, "partial-train-pad-a", 1_024) + domain[:128] + _blob(
        10, "partial-train-pad-b", 1_024
    )
    with pytest.raises(b.OverlapError, match="partial byte overlap"):
        b.build_manifest({"train_0": train_blob}, {"T1": domain}, seed=0)


def test_overlap_audit_rejects_interval_and_partial_between_slices():
    data_a = _blob(11, "span-a", 300)
    data_b = _blob(12, "span-b", 300)
    recs_span = [
        b.HeldOutSlice("s", "d", "a", "same-source", 0, 300, data_a),
        b.HeldOutSlice("s", "d", "b", "same-source", 250, 550, data_b),
    ]
    with pytest.raises(b.OverlapError, match="span overlap"):
        b.audit_overlaps(recs_span, {"train_0": _blob(13, "t", 2_048)})

    header = _blob(14, "shared-header", 128)
    body_a = _blob(15, "body-a", 512)
    body_b = _blob(16, "body-b", 512)
    recs_partial = [
        b.HeldOutSlice(
            "s1", "d1", "a", "source-a", 0, 640, header + body_a
        ),
        b.HeldOutSlice(
            "s2", "d2", "b", "source-b", 0, 640, header + body_b
        ),
    ]
    with pytest.raises(b.OverlapError, match="partial byte overlap"):
        b.audit_overlaps(recs_partial, {"train_0": _blob(17, "t", 2_048)})


def test_e49_density_thresholds_and_reproducibility(built):
    manifest = built["manifest"]
    e49 = manifest["suites"]["e49"]
    assert e49["rare_bytes"] == ["0x7b", "0x09", "0x0d"]
    assert e49["frequent_anchor_bytes"] == ["0x0a", "0x20", "0x65", "0x74"]
    assert e49["frequency_floor"]["min_count"] == 200
    assert e49["frequency_floor"]["min_density"] == pytest.approx(0.0025)
    assert e49["frequency_floor_pass"] is True
    assert e49["scored_bytes"] == 80_000
    assert e49["raw_bytes"] == 80_004
    assert len(e49["slices"]) == 4

    for key in ("0x7b", "0x09", "0x0d"):
        info = e49["per_byte"][key]
        assert info["role"] == "rare_target"
        assert info["count"] >= e49["frequency_floor"]["min_count"]
        assert info["density"] >= e49["frequency_floor"]["min_density"]
        assert info["density"] == pytest.approx(info["count"] / 80_000)
        assert info["meets_frequency_floor"] is True
    for key in ("0x0a", "0x20", "0x65", "0x74"):
        info = e49["per_byte"][key]
        assert info["role"] == "frequent_anchor"
        assert info["count"] >= 200
        assert info["meets_frequency_floor"] is True

    # Reproduce the probe from the manifest seed and verify every pin.
    generated = b.generate_e49_probe(
        seed=e49["generator"]["seed"],
        slice_count=len(e49["slices"]),
        slice_len=e49["generator"]["window_bytes"],
    )
    assert len(generated) == 4
    assert hashlib.sha256(b"".join(generated)).hexdigest() == e49["probe_sha256"]
    for i, (data, meta) in enumerate(zip(generated, e49["slices"])):
        assert len(data) == 20_001
        assert meta["slice_index"] == i
        assert meta["start"] == i * 20_001
        assert meta["end"] == (i + 1) * 20_001
        assert meta["sha256"] == hashlib.sha256(data).hexdigest()
        for key, count in meta["per_byte_counts"].items():
            assert count == data[1:].count(int(key, 16))
    for key, info in e49["per_byte"].items():
        total = sum(data[1:].count(int(key, 16)) for data in generated)
        assert total == info["count"]


def test_e49_frequency_floor_enforced():
    # Four all-space slices have none of the rare targets -> floor failure.
    dense = [b" " * 20_001 for _ in range(4)]
    with pytest.raises(b.EvalV2PlusError, match="frequency floor"):
        b._e49_byte_summary(dense)


def test_determinism_across_seeds():
    layout = b.plan_domain_layout()
    train = {"train_0": _blob(18, "det-train", 65_537)}
    domain = {"T1": _blob(19, "det-domain", layout.total_bytes)}
    probe_hashes = {}
    reference = None
    for seed in (0, 1, 7):
        first = b.build_manifest(train, domain, seed=seed)
        second = b.build_manifest(train, domain, seed=seed)
        assert first["seed"] == seed
        assert first["content_sha256"] == second["content_sha256"]
        assert b.content_sha256(first) == first["content_sha256"]
        assert json.dumps(first, sort_keys=True) == json.dumps(
            second, sort_keys=True
        )
        probe_hashes[seed] = first["suites"]["e49"]["probe_sha256"]
        # CE/routing offsets are seed-independent; compare genuinely distinct
        # seeds rather than two manifests built with the same seed.
        if reference is None:
            reference = first
        else:
            assert first["seed"] != reference["seed"]
            assert first["suites"]["ce"] == reference["suites"]["ce"]
            assert (
                first["suites"]["routing_stress"]
                == reference["suites"]["routing_stress"]
            )
    assert len(set(probe_hashes.values())) == 3


def test_manifest_json_extension_and_digest(built, tmp_path):
    manifest = built["manifest"]
    assert b.verify_manifest_digest(manifest)
    with pytest.raises(b.EvalV2PlusError, match="json"):
        b.write_manifest(tmp_path / "manifest.jsonl", manifest)
    out = b.write_manifest(tmp_path / "manifest.json", manifest)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["content_sha256"] == manifest["content_sha256"]
    assert b.verify_manifest_digest(loaded)


def test_cli_self_test_runs():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "build_eval_v2plus.py"), "--self-test"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "build_eval_v2plus self-test: OK" in proc.stdout
    assert "overlap audit: zero_overlap=True" in proc.stdout
