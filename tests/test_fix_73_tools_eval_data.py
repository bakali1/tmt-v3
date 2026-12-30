"""Focused regression tests for Issue #73 (W2-05, W2-07, W2-08, W2-10, W2-13, W2-17, W2-18)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import calibrate_phase35_l6_router as calib35  # noqa: E402
import calibrate_phase4b_router as calib4b  # noqa: E402
import run_phase3 as p3  # noqa: E402
from tmt3.data import contamination  # noqa: E402
from tmt3.train import tracer  # noqa: E402


# ---------------------------------------------------------------------------
# W2-05: calibrate_phase4b_router writes PARTIAL summary under --max-new-keys
# ---------------------------------------------------------------------------
def test_w2_05_partial_summary_written_on_truncation_source():
    text = (REPO_ROOT / "tools" / "calibrate_phase4b_router.py").read_text(encoding="utf-8")
    assert '"status": "PARTIAL"' in text
    assert '"reason": "max_new_keys_truncation"' in text
    assert "os.fsync(" in text
    assert "os.replace(" in text
    assert '"missing_windows": len(missing_after)' in text


# ---------------------------------------------------------------------------
# W2-07: run_phase3 rejects non-finite NaN/Inf and bool budget fields
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "field",
    ["max_wall_hours", "abort_below_cu", "cu_per_hour", "elapsed_hours_before"],
)
def test_w2_07_phase3_config_rejects_nonfinite(field: str, bad: float):
    cfg = p3.Phase3Config(**{field: bad})
    with pytest.raises(p3.Phase3Error, match="finite"):
        cfg.validate()


@pytest.mark.parametrize("bad", [True, False])
@pytest.mark.parametrize(
    "field",
    ["max_wall_hours", "abort_below_cu", "cu_per_hour", "elapsed_hours_before"],
)
def test_w2_07_phase3_config_rejects_bool(field: str, bad: bool):
    cfg = p3.Phase3Config(**{field: bad})
    with pytest.raises(p3.Phase3Error, match="not bool"):
        cfg.validate()


# ---------------------------------------------------------------------------
# W2-08: parse_colab_usage never crosses newlines
# ---------------------------------------------------------------------------
def test_w2_08_parse_colab_usage_no_cross_newline():
    out = p3.parse_colab_usage("balance: N/A\nusage rate: 1.32 CU/hr")
    assert out == {"balance_cu": None, "usage_rate_cu_per_hour": 1.32}

    normal = p3.parse_colab_usage("Balance: 42.5 CU\nUsage rate: 1.32 CU/hr")
    assert normal == {"balance_cu": 42.5, "usage_rate_cu_per_hour": 1.32}

    as_json = p3.parse_colab_usage('{"balance_cu": 12.0, "usage_rate_cu_per_hour": 0.5}')
    assert as_json == {"balance_cu": 12.0, "usage_rate_cu_per_hour": 0.5}


# ---------------------------------------------------------------------------
# W2-10: split_slots enforces count_core_tokens(chunk) <= cap
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["界" * 256, "!" * 256, "word" * 100])
@pytest.mark.parametrize("cap", [1, 16, 64])
def test_w2_10_split_slots_respects_token_cap(text: str, cap: int):
    chunks = tracer.split_slots(text, cap=cap)
    assert chunks
    for ch in chunks:
        assert tracer.count_core_tokens(ch) <= cap


# ---------------------------------------------------------------------------
# W2-13: contamination checks per-file chunks (no synthetic separator bytes)
# ---------------------------------------------------------------------------
def test_w2_13_disjoint_multifile_dirs_zero_overlap(tmp_path: Path):
    cdir = tmp_path / "corpus"
    pdir = tmp_path / "probe"
    cdir.mkdir()
    pdir.mkdir()
    (cdir / "c1.txt").write_bytes(b"c" * 16)
    (cdir / "c2.txt").write_bytes(b"c" * 16)
    (pdir / "p1.txt").write_bytes(b"p" * 16)
    (pdir / "p2.txt").write_bytes(b"p" * 16)
    report = contamination.check_overlap(cdir, [pdir])
    stats = report.per_probe[str(pdir)]
    assert stats["ngram_overlap"] == 0.0
    assert stats["ngram_hits"] == 0
    assert stats["exact_hits"] == 0
    assert report.flagged is False


def test_w2_13_exact_50b_line_preserved_across_adjacent_probe_files(tmp_path: Path):
    cdir = tmp_path / "corpus2"
    pdir = tmp_path / "probe2"
    cdir.mkdir()
    pdir.mkdir()
    line50 = b"EXACT_MATCH_LINE_" + b"X" * 33
    assert len(line50) == 50
    (cdir / "c1.txt").write_bytes(b"prefix\n" + line50 + b"\n")
    (cdir / "c2.txt").write_bytes(b"other content here\n")
    (pdir / "p1.txt").write_bytes(line50)
    (pdir / "p2.txt").write_bytes(b"disjoint tail without newline")
    report = contamination.check_overlap(cdir, [pdir])
    stats = report.per_probe[str(pdir)]
    assert stats["long_lines"] == 1
    assert stats["exact_hits"] == 1
    assert stats["exact_ratio"] == 1.0


def test_w2_13_cross_file_boundary_does_not_fabricate_ngram_match(tmp_path: Path):
    cfile = tmp_path / "corpus.txt"
    cfile.write_bytes(b"a" * 16 + b"b" * 16 + b"\n")
    pdir = tmp_path / "probe3"
    pdir.mkdir()
    (pdir / "a.txt").write_bytes(b"a" * 16)
    (pdir / "b.txt").write_bytes(b"b" * 16)
    report = contamination.check_overlap(cfile, [pdir])
    stats = report.per_probe[str(pdir)]
    assert stats["ngram_hits"] == 0
    assert stats["ngram_overlap"] == 0.0
    assert report.flagged is False


# ---------------------------------------------------------------------------
# W2-17: seeded topic modes reject k_pre != 4 (including k_pre == 0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode",
    ["topic_4", "topic_fw_coding_stories_math", "topic_fw_stories_code_chess"],
)
@pytest.mark.parametrize("k_pre", [0, 3, 5])
def test_w2_17_topic_modes_reject_bad_k_pre(mode: str, k_pre: int):
    dummy = np.zeros((4, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="requires k_pre == 4"):
        calib35.build_centroids_from_features(
            {"t1": dummy},
            k_pre=k_pre,
            mode=mode,
        )


# ---------------------------------------------------------------------------
# W2-18: calibrate_phase35_l6_router cache fingerprint changes with inputs
# ---------------------------------------------------------------------------
def test_w2_18_feature_cache_fingerprint_sensitive_to_inputs(tmp_path: Path):
    ckpt = tmp_path / "ckpt.npz"
    ckpt.write_bytes(b"ckpt-v1")
    p35_dir = tmp_path / "p35"
    cl_dir = tmp_path / "cl"
    p35_dir.mkdir()
    cl_dir.mkdir()
    kwargs = dict(
        label="core_v2",
        ckpt_path=ckpt,
        phase35_data_dir=p35_dir,
        cl_data_dir=cl_dir,
        layer=6,
        n_windows_per_file=4,
        pool_windows_per_source=4,
        steps_per_task=10,
        val_windows=2,
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        val_frac=0.1,
        seed=0,
    )
    fp0 = calib35._feature_cache_fingerprint(**kwargs)
    assert fp0 != calib35._feature_cache_fingerprint(**{**kwargs, "seq_len": 64})
    assert fp0 != calib35._feature_cache_fingerprint(**{**kwargs, "batch_size": 4})
    assert fp0 != calib35._feature_cache_fingerprint(**{**kwargs, "grad_accum": 2})
    assert fp0 != calib35._feature_cache_fingerprint(**{**kwargs, "val_frac": 0.2})

    ckpt.write_bytes(b"ckpt-v2-changed")
    assert fp0 != calib35._feature_cache_fingerprint(**kwargs)
