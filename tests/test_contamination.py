"""W6 gates: contamination guard + secrets/corpus discipline.

Covers the three Phase-0 gates from the swarm plan §4 W6:
- a known-overlapping synthetic corpus is flagged against its probe, a clean
  one is not;
- ``git ls-files data/`` is empty (zero committed corpus lines);
- ``tools/check_secrets.sh`` flags a planted fake secret in a scratch tree and
  passes on this repo.
"""

import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

import tmt3.data.contamination as contamination
from tmt3.data.contamination import (
    MIN_LINE_BYTES,
    NGRAM_SIZE,
    Report,
    _check_overlap,
    _exact_metrics,
    _ngram_metrics,
    check_overlap,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SECRETS_SCRIPT = REPO_ROOT / "tools" / "check_secrets.sh"


def _require_git() -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")


def _is_git_repo(cwd: Path) -> bool:
    r = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    return r.returncode == 0 and r.stdout.strip() == "true"


def _run_secrets(cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SECRETS_SCRIPT)], cwd=cwd, capture_output=True, text=True
    )


# --------------------------------------------------------------------------- #
# Overlap checker
# --------------------------------------------------------------------------- #


def test_overlapping_corpus_is_flagged(tmp_path):
    shared = [
        "The expedition crossed the frozen river before sunrise and pitched camp on the far bank.",
        "Every instrument was checked twice, yet the barometer still drifted by two millibars.",
        "At dusk the radio operator logged a carrier wave that matched no known station.",
    ]
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(shared + ["Unrelated filler about municipal budgets."]) + "\n")
    probe = tmp_path / "probe.txt"
    probe.write_text("\n".join(shared) + "\n")

    report = check_overlap(corpus, [probe])

    assert isinstance(report, Report)
    assert report.flagged
    stats = report.per_probe[str(probe)]
    assert stats["exact_ratio"] == 1.0
    assert stats["ngram_overlap"] == 1.0


def test_clean_corpus_is_not_flagged(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "Baking sourdough requires patience: feed the starter, wait for bubbles, fold gently.\n"
        * 5
    )
    probe = tmp_path / "probe.txt"
    probe.write_text(
        "Quantum chromodynamics describes gluon interactions under a gauge symmetry.\n" * 3
    )

    report = check_overlap(corpus, [probe])

    assert not report.flagged
    stats = report.per_probe[str(probe)]
    assert stats["exact_hits"] == 0
    assert stats["ngram_overlap"] < 0.10


# --------------------------------------------------------------------------- #
# Overlap checker: brute-force equivalence, determinism, performance
# --------------------------------------------------------------------------- #


def _bruteforce_ngram(corpus: bytes, probe: bytes, n: int = NGRAM_SIZE):
    """Reference implementation: exact-distinct per-window Python sets."""
    if len(probe) < n:
        return 0, 0, 0.0
    probe_grams = {probe[i : i + n] for i in range(len(probe) - n + 1)}
    remaining = set(probe_grams)
    found = 0
    for i in range(len(corpus) - n + 1):
        gram = corpus[i : i + n]
        if gram in remaining:
            remaining.discard(gram)
            found += 1
            if not remaining:
                break
    total = len(probe_grams)
    return total, found, found / total if total else 0.0


def _bruteforce_exact(corpus: bytes, probe: bytes):
    long_lines = [line for line in probe.splitlines() if len(line) >= MIN_LINE_BYTES]
    hits = sum(1 for line in long_lines if line in corpus)
    ratio = hits / len(long_lines) if long_lines else 0.0
    return len(long_lines), hits, ratio


_NGRAM_FIXTURES = [
    # repeated windows in both probe and corpus
    (
        b"the quick brown fox jumps over the lazy dog. " * 20 + b"tail-unique",
        b"the quick brown fox jumps over the lazy dog. " * 12 + b"other-tail",
    ),
    # zero overlap
    (
        b"baking sourdough requires patience and a warm kitchen. " * 15,
        b"quantum chromodynamics describes gluon interactions. " * 12,
    ),
    # partial overlap, repeated blocks and straddling line boundaries
    (
        b"0123456789abcdefghijklmnopqrstuvwxyz" * 8 + b"\nsecond block here\n" * 4,
        b"0123456789abcdefghijklmnopqrstuvwxyz" * 3
        + b"\nsecond block here\n"
        + b"completely novel suffix " * 3,
    ),
    # probe shorter than the window size
    (b"some corpus bytes " * 10, b"too short"),
    # corpus shorter than the window size
    (b"tiny", b"probe bytes that are much longer than the corpus " * 3),
    # empty corpus and empty probe
    (b"", b"probe with enough bytes to make regular windows " * 2),
    (b"corpus with plenty of bytes to make windows " * 2, b""),
]


@pytest.mark.parametrize("corpus,probe", _NGRAM_FIXTURES)
def test_ngram_metrics_match_bruteforce(corpus, probe):
    assert _ngram_metrics(corpus, probe) == _bruteforce_ngram(corpus, probe)


def test_ngram_metrics_generic_window_size_matches_bruteforce():
    corpus = b"abcabcabcXYZabcabcabc" * 5 + b"trailing text"
    probe = b"XYZabcabcabc" * 7 + b"tail"
    for n in (1, 7, 17, 33):
        assert _ngram_metrics(corpus, probe, n=n) == _bruteforce_ngram(
            corpus, probe, n=n
        )


@pytest.mark.parametrize("corpus,probe", _NGRAM_FIXTURES)
def test_ngram_hash_collisions_still_exact(corpus, probe, monkeypatch):
    """Force every window to the same hash; exact byte resolution must hold."""

    def zero_hashes(data, n):
        return np.zeros(max(0, len(data) - n + 1), dtype=np.uint64)

    monkeypatch.setattr(contamination, "_hash_windows", zero_hashes)
    assert _ngram_metrics(corpus, probe) == _bruteforce_ngram(corpus, probe)


_EXACT_FIXTURES = [
    # mid-line occurrence
    (
        b"prefix text "
        + b"the line appears mid corpus and continues right here\nother line\n",
        b"the line appears mid corpus and continues right here\n",
    ),
    # boundaries: line at corpus start and line at corpus end
    (
        b"starts exactly at corpus boundary here\nmiddle filler line\n"
        b"ends exactly at the corpus boundary!!",
        b"starts exactly at corpus boundary here\n"
        b"ends exactly at the corpus boundary!!\n",
    ),
    # near miss sharing the first 40 bytes but differing later
    (
        b"header line\n" + b"A" * 40 + b" first tail variant\n" + b"footer line\n",
        b"A" * 40 + b" second tail variant\n",
    ),
    # same shared prefix, one matching and one near miss
    (
        b"pre\n" + b"B" * 40 + b" matching tail here\n" + b"post\n",
        b"B" * 40 + b" near miss tail here\n" + b"\n" + b"B" * 40
        + b" matching tail here\n",
    ),
    # exact 40-byte line, duplicated in probe
    (
        b"xx" + b"C" * 40 + b"yy",
        (b"C" * 40 + b"\n") * 2,
    ),
    # corpus too short / no long lines in probe
    (b"short corpus", b"a line that is definitely longer than forty bytes total\n"),
    (b"some corpus text " * 10, b"tiny\nlines\nonly\n"),
    # CRLF and empty lines
    (
        b"windows line endings cannot hide this text\r\nanother line\r\n",
        b"windows line endings cannot hide this text\r\n\r\n",
    ),
]


@pytest.mark.parametrize("corpus,probe", _EXACT_FIXTURES)
def test_exact_metrics_match_bruteforce(corpus, probe):
    assert _exact_metrics(corpus, probe) == _bruteforce_exact(corpus, probe)


@pytest.mark.parametrize("corpus,probe", _EXACT_FIXTURES)
def test_exact_hash_collisions_still_exact(corpus, probe, monkeypatch):
    """Force all prefix hashes to collide; exact byte verification must hold."""

    def zero_hashes(data, n):
        return np.zeros(max(0, len(data) - n + 1), dtype=np.uint64)

    def zero_blocks(blocks, n):
        return np.zeros(len(blocks) // n, dtype=np.uint64)

    monkeypatch.setattr(contamination, "_hash_windows", zero_hashes)
    monkeypatch.setattr(contamination, "_hash_blocks", zero_blocks)
    assert _exact_metrics(corpus, probe) == _bruteforce_exact(corpus, probe)


def test_overlap_report_exact_matches_bruteforce(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(
        b"intro line\n"
        + b"a shared long line that is copied verbatim into the probe right here\n"
        + b"some unique corpus content for ngrams 1234567890\n" * 3
    )
    probe = tmp_path / "probe.txt"
    probe.write_bytes(
        b"a shared long line that is copied verbatim into the probe right here\n"
        + b"a near miss line that shares the first forty bytes!!\n"
        + b"unrelated probe words to create fresh windows " * 2
    )
    report = check_overlap(corpus, [probe])
    stats = report.per_probe[str(probe)]
    exact = (stats["long_lines"], stats["exact_hits"], stats["exact_ratio"])
    assert exact == _bruteforce_exact(corpus.read_bytes(), probe.read_bytes())
    ngram = (stats["probe_ngrams"], stats["ngram_hits"], stats["ngram_overlap"])
    assert ngram == _bruteforce_ngram(corpus.read_bytes(), probe.read_bytes())
    assert set(stats) == {
        "corpus_bytes",
        "probe_bytes",
        "long_lines",
        "exact_hits",
        "exact_ratio",
        "ngram_size",
        "probe_ngrams",
        "ngram_hits",
        "ngram_overlap",
        "flagged",
    }


def test_overlap_determinism_across_runs_and_workers(tmp_path):
    corpus = tmp_path / "corpus.txt"
    shared = (
        b"determinism probe line one that appears in the corpus text exactly\n"
        b"prefix " + b"the quick brown fox jumps over the lazy dog again" + b" suffix\n"
    )
    corpus.write_bytes(shared + b"corpus-only filler text " * 20)
    p1 = tmp_path / "p1.txt"
    p1.write_bytes(shared + b"probe one unique tail " * 5)
    p2 = tmp_path / "p2.txt"
    p2.write_bytes(b"probe two totally unrelated words " * 10)

    seq_a = _check_overlap(corpus, [p1, p2], workers=1)
    seq_b = _check_overlap(corpus, [p1, p2], workers=1)
    par_a = _check_overlap(corpus, [p1, p2], workers=2)
    par_b = check_overlap(corpus, [p1, p2])
    par_c = check_overlap(corpus, [p1, p2])
    assert seq_a == seq_b == par_a == par_b == par_c
    assert list(par_a.per_probe) == [str(p1), str(p2)]


def _write_pseudo_random_text(path: Path, size: int, seed: int) -> None:
    alphabet = np.frombuffer(
        b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.;:-\n",
        dtype=np.uint8,
    )
    rng = np.random.default_rng(seed)
    chunk = 1 << 20
    remaining = size
    with open(path, "wb") as handle:
        while remaining > 0:
            take = min(chunk, remaining)
            idx = rng.integers(0, len(alphabet), size=take, dtype=np.uint8)
            handle.write(alphabet[idx].tobytes())
            remaining -= take


def _peak_rss_bytes() -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def test_performance_and_memory_gate(tmp_path):
    """>=20 MB synthetic probe vs 5 MB corpus: both tests under 30 s, <1.5 GB."""
    corpus_path = tmp_path / "corpus.bin"
    probe_path = tmp_path / "probe.bin"
    corpus_size = 5 * 1024 * 1024
    probe_size = 20 * 1024 * 1024
    _write_pseudo_random_text(corpus_path, corpus_size, seed=11)
    _write_pseudo_random_text(probe_path, probe_size, seed=22)
    # Embed ~10% of the corpus into the probe so both exact and n-gram paths
    # exercise real overlap (candidate lines and matched hashes).
    corpus_bytes = corpus_path.read_bytes()
    with open(probe_path, "r+b") as handle:
        for k in range(8):
            src_off = (k * 613_000) % (corpus_size - 220_000)
            dst_off = (k * 2_400_000 + 1000) % (probe_size - 220_000)
            handle.seek(dst_off)
            handle.write(corpus_bytes[src_off : src_off + 220_000])

    start = time.perf_counter()
    report = check_overlap(corpus_path, [probe_path])
    elapsed = time.perf_counter() - start
    peak_bytes = _peak_rss_bytes()
    stats = report.per_probe[str(probe_path)]
    assert stats["probe_bytes"] == probe_size
    assert stats["corpus_bytes"] == corpus_size
    assert elapsed < 30.0, f"contamination guard took {elapsed:.2f}s (limit 30s)"
    assert peak_bytes < int(1.5 * 1024**3), (
        f"peak RSS {peak_bytes / 1024**2:.1f} MB (limit 1536 MB); "
        f"elapsed {elapsed:.2f}s"
    )


# --------------------------------------------------------------------------- #
# Corpus discipline
# --------------------------------------------------------------------------- #


def test_no_corpus_files_tracked_under_data():
    _require_git()
    if not _is_git_repo(REPO_ROOT):
        pytest.skip("not a git repository")
    r = subprocess.run(
        ["git", "ls-files", "data/"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", f"corpora must never be committed: {r.stdout}"


# --------------------------------------------------------------------------- #
# Secrets discipline
# --------------------------------------------------------------------------- #


def test_check_secrets_flags_planted_secret(tmp_path):
    _require_git()
    assert SECRETS_SCRIPT.exists(), f"missing {SECRETS_SCRIPT}"
    subprocess.run(
        ["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True
    )
    # Assembled at runtime so this tracked test file never contains a literal key.
    fake_key = "AKIA" + "Q" * 16
    (tmp_path / "leak.txt").write_text(f"aws_access_key_id = {fake_key}\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "corpus.txt").write_text("committed corpus\n")
    (tmp_path / "model.ckpt").write_bytes(b"not really a checkpoint")
    subprocess.run(
        ["git", "add", "leak.txt", "data/corpus.txt", "model.ckpt"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )

    r = _run_secrets(tmp_path)

    assert r.returncode == 1, f"expected a hit\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    assert "leak.txt" in r.stdout
    assert "data/corpus.txt" in r.stdout
    assert "model.ckpt" in r.stdout
    # The matched key itself must never be echoed.
    assert fake_key not in r.stdout


def test_check_secrets_passes_on_clean_repo():
    _require_git()
    if not SECRETS_SCRIPT.exists():
        pytest.fail(f"missing {SECRETS_SCRIPT}")
    if not _is_git_repo(REPO_ROOT):
        pytest.skip("not a git repository")
    r = _run_secrets(REPO_ROOT)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
