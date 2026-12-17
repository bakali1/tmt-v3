"""Contamination guard: corpus-vs-probe overlap checker.

Ported from the fork's ``tools/decontaminate.py`` overlap rule, trimmed to the
*guard only*: no corpus fetching, snapshot pinning, or decontamination run -
those happen before Phase 3 (unified plan §8 Phase 0 deliverable 5).

Two complementary tests per probe, both reported as fractions:

* **exact substring** - the fork rule (``fetch_eval_data.DUP_THRESH``): a probe
  is suspicious when at least ``EXACT_THRESH`` of its long lines (>= 40 bytes)
  appear verbatim in the corpus. Catches copied passages.
* **byte n-gram overlap** - fraction of the probe's distinct ``NGRAM_SIZE``
  byte n-grams that also occur in the corpus. Catches copied fragments that
  straddle line boundaries and near-verbatim reuse that line matching misses.

Either test crossing its threshold flags the probe. This is a guard, not a
proof of independence: heavy templating and paraphrase can still slip past.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Fork default (``fetch_eval_data.DUP_THRESH``): >= 60% of long lines copied.
EXACT_THRESH = 0.6
#: Fraction of a probe's distinct byte n-grams that must occur in the corpus.
NGRAM_THRESH = 0.10
#: Byte n-gram length. 32 bytes is roughly a short phrase - long enough that
#: accidental English overlap is rare, short enough to catch partial copies.
NGRAM_SIZE = 32
#: Minimum line length for the exact-substring test (fork rule).
MIN_LINE_BYTES = 40


@dataclass
class Report:
    #: probe name -> overlap metrics (exact substring hits, n-gram overlap, ...)
    per_probe: dict[str, dict[str, float]] = field(default_factory=dict)
    flagged: bool = False


def _read_bytes(path: str | Path) -> bytes:
    """Read a file, or every file under a directory (sorted for determinism)."""
    p = Path(path)
    if p.is_dir():
        return b"".join(f.read_bytes() for f in sorted(p.rglob("*")) if f.is_file())
    return p.read_bytes()


def _exact_metrics(corpus: bytes, probe: bytes) -> tuple[int, int, float]:
    """(long lines, lines found verbatim in corpus, ratio)."""
    long_lines = [line for line in probe.splitlines() if len(line) >= MIN_LINE_BYTES]
    hits = sum(1 for line in long_lines if line in corpus)
    ratio = hits / len(long_lines) if long_lines else 0.0
    return len(long_lines), hits, ratio


def _ngram_metrics(
    corpus: bytes, probe: bytes, n: int = NGRAM_SIZE
) -> tuple[int, int, float]:
    """(distinct probe n-grams, those found in corpus, overlap ratio)."""
    if len(probe) < n:
        return 0, 0, 0.0
    probe_grams = {probe[i : i + n] for i in range(len(probe) - n + 1)}
    remaining = set(probe_grams)
    found = 0
    # O(len(corpus) * n) deliberately simple: Phase 0 runs on sampled corpora.
    for i in range(len(corpus) - n + 1):
        gram = corpus[i : i + n]
        if gram in remaining:
            remaining.discard(gram)
            found += 1
            if not remaining:
                break
    total = len(probe_grams)
    return total, found, found / total if total else 0.0


def check_overlap(corpus_path: str | Path, probe_paths: list[str | Path]) -> Report:
    """Check every probe domain against the corpus and flag any overlap.

    Paths may be files or directories (directories are read recursively).
    Comparison is on raw bytes; the report carries per-probe metrics and a
    single ``flagged`` verdict.
    """
    corpus = _read_bytes(corpus_path)
    report = Report()
    for probe_path in probe_paths:
        probe = _read_bytes(probe_path)
        long_lines, exact_hits, exact_ratio = _exact_metrics(corpus, probe)
        probe_ngrams, ngram_hits, ngram_overlap = _ngram_metrics(corpus, probe)
        flagged = (
            (long_lines > 0 and exact_ratio >= EXACT_THRESH)
            or ngram_overlap >= NGRAM_THRESH
        )
        report.per_probe[str(probe_path)] = {
            "corpus_bytes": len(corpus),
            "probe_bytes": len(probe),
            "long_lines": long_lines,
            "exact_hits": exact_hits,
            "exact_ratio": exact_ratio,
            "ngram_size": NGRAM_SIZE,
            "probe_ngrams": probe_ngrams,
            "ngram_hits": ngram_hits,
            "ngram_overlap": ngram_overlap,
            "flagged": flagged,
        }
        report.flagged = report.flagged or flagged
    return report
