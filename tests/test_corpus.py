"""Gate: deterministic, contamination-guarded corpus sampling (W-C6, Phase 2).

Covers the Phase 2 corpus-sample contract from the swarm plan:
- same seed -> identical manifest; a different seed -> a different sample;
- manifest sha256s verify against the files actually written;
- an overlapping probe makes ``build_sample`` refuse with a named error;
- sampling is independent of file enumeration order;
- output stays under the given ``out_dir`` and tests never write into the
  repo's ``data/`` (zero committed corpus lines).
"""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from tmt3.data import corpus
from tmt3.data.corpus import (
    CorpusContaminationError,
    CorpusSourceError,
    SampleManifest,
    build_sample,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _text(tag: str, line: str, repeats: int = 16) -> str:
    return "".join(
        f"{tag} {i:02d}: {line}; the observation was logged and checked twice.\n"
        for i in range(repeats)
    )


FIXTURE_FILES = {
    "alpha.txt": _text("alpha", "the river ran cold past the old mill"),
    "nested/beta.txt": _text("beta", "the telescope tracked a slow comet"),
    "gamma.txt": _text("gamma", "the bakery smelled of warm rye"),
}

CLEAN_PROBE = (
    "Quantum chromodynamics describes gluon interactions under a gauge symmetry.\n"
    "The Hamiltonian of the double pendulum is chaotic for generic initial data.\n"
) * 3


def _write_tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return root


@pytest.fixture
def sources(tmp_path, monkeypatch) -> Path:
    src = _write_tree(tmp_path / "sources", FIXTURE_FILES)
    monkeypatch.setattr(corpus, "DEFAULT_SOURCE_DIRS", (str(src),))
    return src


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #


def test_same_seed_gives_identical_manifest(tmp_path, sources):
    m1 = build_sample(tmp_path / "a", max_bytes=700, seed=7)
    m2 = build_sample(tmp_path / "b", max_bytes=700, seed=7)

    assert isinstance(m1, SampleManifest)
    assert m1 == m2
    assert m1.seed == 7
    assert m1.files, "the sample must not be empty"
    assert m1.decontaminated_against == []


def test_different_seed_gives_different_sample(tmp_path, sources):
    m1 = build_sample(tmp_path / "a", max_bytes=700, seed=1)
    m2 = build_sample(tmp_path / "b", max_bytes=700, seed=2)

    assert m1.files != m2.files, "a different seed must change the sampled bytes"


def test_sampling_is_file_order_independent(tmp_path, monkeypatch, sources):
    m1 = build_sample(tmp_path / "a", max_bytes=700, seed=11)

    # Recreate the same tree with the files written in reverse order.
    other = tmp_path / "other"
    for rel in sorted(FIXTURE_FILES, reverse=True):
        target = other / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(FIXTURE_FILES[rel])
    monkeypatch.setattr(corpus, "DEFAULT_SOURCE_DIRS", (str(other),))
    m2 = build_sample(tmp_path / "b", max_bytes=700, seed=11)

    assert m1 == m2


# --------------------------------------------------------------------------- #
# Manifest integrity
# --------------------------------------------------------------------------- #


def test_manifest_hashes_verify_against_written_files(tmp_path, sources):
    out = tmp_path / "sample"
    manifest = build_sample(out, max_bytes=900, seed=3)

    assert manifest.total_bytes <= 900
    assert manifest.total_bytes == sum((out / rel).stat().st_size for rel in manifest.files)
    for rel, digest in manifest.files.items():
        target = out / rel
        assert target.is_file()
        assert target.resolve().is_relative_to(out.resolve())
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["files"] == manifest.files
    assert on_disk["seed"] == 3


def test_budget_caps_and_uses_available_text(tmp_path, sources):
    total_source = sum(len(text.encode()) for text in FIXTURE_FILES.values())
    manifest = build_sample(tmp_path / "a", max_bytes=total_source * 2, seed=0)

    assert manifest.total_bytes == total_source
    assert len(manifest.files) == len(FIXTURE_FILES)


# --------------------------------------------------------------------------- #
# Contamination guard
# --------------------------------------------------------------------------- #


def test_overlapping_probe_refuses_with_named_error(tmp_path, sources):
    probe = tmp_path / "probe.txt"
    probe.write_text((sources / "alpha.txt").read_text())
    out = tmp_path / "sample"

    with pytest.raises(CorpusContaminationError) as excinfo:
        build_sample(out, max_bytes=10_000, seed=0, probe_paths=(probe,))

    assert str(probe) in str(excinfo.value)
    assert not (out / "manifest.json").exists()
    assert not list(out.glob("**/*.txt"))


def test_clean_probe_is_recorded_not_flagged(tmp_path, sources):
    probe = tmp_path / "probe.txt"
    probe.write_text(CLEAN_PROBE)

    manifest = build_sample(
        tmp_path / "sample", max_bytes=800, seed=0, probe_paths=(probe,)
    )

    assert manifest.decontaminated_against == [str(probe)]


def test_missing_probe_is_an_error(tmp_path, sources):
    with pytest.raises(FileNotFoundError):
        build_sample(
            tmp_path / "sample",
            max_bytes=100,
            probe_paths=(tmp_path / "does-not-exist.txt",),
        )


def test_no_source_text_is_a_named_error(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(corpus, "DEFAULT_SOURCE_DIRS", (str(empty),))

    with pytest.raises(CorpusSourceError):
        build_sample(tmp_path / "out", max_bytes=100)


# --------------------------------------------------------------------------- #
# Location discipline
# --------------------------------------------------------------------------- #


def test_writes_stay_under_out_dir_and_repo_data_untouched(tmp_path, sources):
    repo_data = REPO_ROOT / "data"
    before = sorted(str(p.relative_to(repo_data)) for p in repo_data.rglob("*"))

    out = tmp_path / "deep" / "sample"
    manifest = build_sample(out, max_bytes=600, seed=5)

    after = sorted(str(p.relative_to(repo_data)) for p in repo_data.rglob("*"))
    assert after == before, "tests must not write into the repo's data/"
    for rel in manifest.files:
        assert (out / rel).resolve().is_relative_to(out.resolve())


def test_refuses_out_dir_in_repo_outside_data(sources):
    out = REPO_ROOT / "runs" / "_corpus_gate_should_not_exist"
    try:
        with pytest.raises(ValueError, match="data/"):
            build_sample(out, max_bytes=100)
    finally:
        shutil.rmtree(out, ignore_errors=True)
