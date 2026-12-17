"""W6 gates: contamination guard + secrets/corpus discipline.

Covers the three Phase-0 gates from the swarm plan §4 W6:
- a known-overlapping synthetic corpus is flagged against its probe, a clean
  one is not;
- ``git ls-files data/`` is empty (zero committed corpus lines);
- ``tools/check_secrets.sh`` flags a planted fake secret in a scratch tree and
  passes on this repo.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from tmt3.data.contamination import Report, check_overlap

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
