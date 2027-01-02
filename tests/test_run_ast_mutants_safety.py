"""Safety regression tests for tools/run_ast_mutants.py."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_runner():
    path = ROOT / "tools" / "run_ast_mutants.py"
    spec = importlib.util.spec_from_file_location(
        "_run_ast_mutants_safety", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["_run_ast_mutants_safety"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def runner():
    return _load_runner()


def test_module_path_escape_rejected(runner, tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("x = 2\n", encoding="utf-8")
    (repo / "src" / "link_out.py").symlink_to(outside)

    mutant_root = tmp_path / "mutant_src"
    mutant_root.mkdir(parents=True)
    (mutant_root / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (mutant_root / "link_out.py").symlink_to(outside)

    for bad in (
        "/etc/passwd",
        str(outside),
        "../outside.py",
        "src/../../outside.py",
        "src/link_out.py",
    ):
        with pytest.raises(ValueError):
            runner._validate_module_path(bad, repo)

    repo_path, _ = runner._validate_module_path("src/ok.py", repo)
    assert repo_path == (repo / "src" / "ok.py").resolve()
    repo_path, mutant_path = runner._validate_module_path(
        "src/ok.py", repo, mutant_root
    )
    assert repo_path == (repo / "src" / "ok.py").resolve()
    assert mutant_path == (mutant_root / "ok.py").resolve()

    # A symlink inside the copied mutant tree escaping outside is rejected.
    with pytest.raises(ValueError):
        runner._validate_module_path("src/link_out.py", repo, mutant_root)

    assert runner.main(["--dry-run", "--modules", "/etc/passwd"]) == 2
    assert runner.main(["--dry-run", "--modules", "../outside.py"]) == 2


def test_keyboard_interrupt_restores_original_bytes(runner, tmp_path, monkeypatch):
    source = "def is_positive(x):\n    return x > 0\n"
    sites = runner.discover_mutants("src/m.py", source, 10)
    assert sites

    mutant_root = tmp_path / "mutant_src"
    mutant_root.mkdir()
    mutant_file = mutant_root / "m.py"
    original_bytes = source.encode("utf-8") + b"\xff# sentinel\n"
    mutant_file.write_bytes(original_bytes)

    def _interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner.subprocess, "run", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner._run_mutant(
            site=sites[0],
            orig_source=source,
            mutant_src_root=mutant_root,
            mutant_file=mutant_file,
            python_exe=sys.executable,
            tests=["unused.py"],
            timeout_sec=1,
            cwd=tmp_path,
            extra_pythonpath=[],
        )
    assert mutant_file.read_bytes() == original_bytes


def test_validate_workdir_rejects_bidirectional_ancestors(runner, tmp_path):
    repo_root = tmp_path / "repo"
    (repo_root / "src").mkdir(parents=True)

    # workdir is an ancestor of repo_root (still inside /tmp, so only the
    # bidirectional ancestry guard rejects it).
    with pytest.raises(ValueError):
        runner._validate_workdir(tmp_path, repo_root)

    # repo_root is an ancestor of workdir.
    nested = repo_root / "nested"
    nested.mkdir()
    with pytest.raises(ValueError):
        runner._validate_workdir(nested, repo_root)

    # Equal paths are rejected in both directions.
    with pytest.raises(ValueError):
        runner._validate_workdir(repo_root, repo_root)

    # The temp root itself is never an acceptable workdir.
    with pytest.raises(ValueError):
        runner._validate_workdir(Path(tempfile.gettempdir()), repo_root)

    valid_path = Path(tempfile.gettempdir()) / "tmt3_safety_valid_subdir"
    valid = runner._validate_workdir(valid_path, repo_root)
    assert valid == valid_path.resolve()


def test_output_guard_rejects_unsafe_paths(runner, tmp_path):
    unsafe = (
        str(ROOT / "src" / "mutants_report.json"),
        str(tmp_path / "mutants_report.py"),
        str(tmp_path / "mutants_report.JSONL"),
        str(tmp_path / "mutants_report.jsonl"),
    )
    for path in unsafe:
        assert runner.main(["--dry-run", "--output", path]) == 2

    # Existing .json symlink pointing at a .py file is rejected after resolve.
    target = tmp_path / "target.py"
    target.write_text("x = 1\n", encoding="utf-8")
    link = tmp_path / "report.json"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        runner._validate_output_path(str(link), ROOT)

    valid = runner._validate_output_path(
        str(tmp_path / "mutants_report.JSON"), ROOT
    )
    assert valid == (tmp_path / "mutants_report.JSON").resolve()


def test_pytest_usage_error_classified_invalid(runner, tmp_path):
    source = "def is_positive(x):\n    return x > 0\n"
    sites = runner.discover_mutants("src/m.py", source, 10)
    assert sites

    mutant_root = tmp_path / "mutant_src"
    mutant_root.mkdir()
    mutant_file = mutant_root / "m.py"
    mutant_file.write_text(source, encoding="utf-8")

    result = runner._run_mutant(
        site=sites[0],
        orig_source=source,
        mutant_src_root=mutant_root,
        mutant_file=mutant_file,
        python_exe=sys.executable,
        tests=[str(tmp_path / "missing.py")],
        timeout_sec=60,
        cwd=tmp_path,
        extra_pythonpath=[],
    )
    assert result.returncode == 4
    assert result.status == "invalid"
    assert result.status != "killed"
    assert mutant_file.read_text(encoding="utf-8") == source


def test_atomic_output_does_not_overwrite_hardlinked_src(runner, tmp_path):
    import json
    import os

    fake_src = tmp_path / "repo" / "src"
    fake_src.mkdir(parents=True)
    src_file = fake_src / "m.py"
    orig = "x = 42  # sentinel\n"
    src_file.write_text(orig, encoding="utf-8")

    out_path = tmp_path / "report.json"
    os.link(src_file, out_path)
    src_inode = src_file.stat().st_ino
    assert out_path.stat().st_ino == src_inode

    payload = json.dumps({"summary": {"total": 0}}, indent=2) + "\n"
    runner._write_json_atomic(out_path, payload)

    assert src_file.read_text(encoding="utf-8") == orig
    assert src_file.stat().st_ino == src_inode
    assert out_path.stat().st_ino != src_inode
    assert json.loads(out_path.read_text(encoding="utf-8")) == {"summary": {"total": 0}}
    assert list(tmp_path.glob(".report.json.*.tmp")) == []


def test_seeded_sampling_covers_sparse_tail(runner):
    source = "x = a + b\n" * 20 + ("\n" * 19 + "x = a + b\n") * 3
    discover = runner.discover_mutants
    sample = discover("m.py", source, 4)
    assert [((s.lineno - 1) // 20) for s in sample] == [0, 1, 2, 3]
    assert sample == discover("m.py", source, 4, seed=runner.DEFAULT_SEED)
    assert discover("m.py", source, 4, seed=1) != discover("m.py", source, 4, seed=2)
    larger = discover("m.py", source, 12)
    assert len({s.path for s in larger}) == 12
    assert discover("m.py", source, 0) == discover("m.py", source, 100)


def test_cli_records_seed(runner, tmp_path, monkeypatch, capsys):
    import json

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src/m.py").write_text("x = a + b\n" * 20)
    monkeypatch.setattr(runner, "_repo_root", lambda: repo)
    output = tmp_path / "report.json"
    args = ["--modules", "src/m.py", "--seed", "73", "--max-per-module", "2"]
    assert runner.main([*args, "--workdir", str(tmp_path / "work"), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["summary"]["seed"] == 73
    assert "seed=73" in capsys.readouterr().out
    assert runner.main([*args, "--dry-run"]) == 0
    dry_run = capsys.readouterr().out
    assert "seed=73" in dry_run
    assert all(item["id"] in dry_run for item in report["results"])
