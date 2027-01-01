"""Pinned Phase 5 sources and full-blob #82 auditing."""

from tmt3.eval.ce_ruler import _has_partial_byte_overlap

SOURCES = {
    "T4": {
        "repo": "python/cpython", "tag": "v3.12.7", "license": "PSF-2.0",
        "path": "Lib/**/*.py excluding tests",
        "archive_sha256": "0c4db8f00ab490bfb5a4b0d0e763319d017226b5521f97e851412342ff04d459",
    },
    "T5": {
        "repo": "unicode-org/cldr", "tag": "release-46", "license": "Unicode-3.0",
        "path": "common/main/*.xml localeDisplayNames",
        "archive_sha256": "38d1c932835087749f278e2b835dd00b8706a4fe526f16ddc4b05a11ab839917",
    },
}


def overlap_pairs(evals, training):
    """Check every pair, including each task against its own train split."""
    return [(e, t) for e, a in evals.items() for t, b in training.items()
            if _has_partial_byte_overlap(a, b)]


def assert_disjoint(evals, training):
    if failures := overlap_pairs(evals, training):
        raise ValueError(f"#82 eval/train overlap: {failures}")
