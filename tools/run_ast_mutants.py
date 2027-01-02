#!/usr/bin/env python3
"""Deterministic AST mutant runner for tmt-v3.

Copies the repository's `src/` tree into an isolated temporary directory under
`--workdir` (must resolve outside the git repository root and inside a temp
location such as `/tmp`), applies one deterministic AST mutation at a time to
the copied module, and executes `pytest` with `PYTHONPATH` pointing to the
mutated copy so tracked files under `src/` are never modified.

Examples:
    python3 tools/run_ast_mutants.py --self-test
    python3 tools/run_ast_mutants.py --dry-run --max-per-module 15
    python3 tools/run_ast_mutants.py --max-per-module 15 --output /tmp/mutants_report.json
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_SEED = 42
DEFAULT_WORKDIR = "/tmp/tmt3_swarm_wt/mutants-run"

DEFAULT_MODULE_TESTS: Dict[str, List[str]] = {
    "src/tmt3/moe/router.py": ["tests/test_phase4b_moe.py"],
    "src/tmt3/moe/package.py": ["tests/test_phase5_package_contract.py"],
    "src/tmt3/eval/ce_ruler.py": ["tests/test_ce_ruler.py"],
    "src/tmt3/cl/t0_cache.py": ["tests/test_t0_cache.py"],
}

DEFAULT_MODULES = list(DEFAULT_MODULE_TESTS.keys())

CMP_FLIPS: Dict[type, Tuple[type, str]] = {
    ast.Lt: (ast.LtE, "cmp_lt_to_lte"),
    ast.LtE: (ast.Lt, "cmp_lte_to_lt"),
    ast.Gt: (ast.GtE, "cmp_gt_to_gte"),
    ast.GtE: (ast.Gt, "cmp_gte_to_gt"),
    ast.Eq: (ast.NotEq, "cmp_eq_to_neq"),
    ast.NotEq: (ast.Eq, "cmp_neq_to_eq"),
}

BOOL_FLIPS: Dict[type, Tuple[type, str]] = {
    ast.And: (ast.Or, "bool_and_to_or"),
    ast.Or: (ast.And, "bool_or_to_and"),
}

BIN_FLIPS: Dict[type, Tuple[type, str]] = {
    ast.Add: (ast.Sub, "arith_add_to_sub"),
    ast.Sub: (ast.Add, "arith_sub_to_add"),
    ast.Mult: (ast.FloorDiv, "arith_mul_to_floordiv"),
    ast.FloorDiv: (ast.Mult, "arith_floordiv_to_mul"),
}


@dataclass(frozen=True)
class MutantSite:
    id: str
    module: str
    lineno: int
    col: int
    op: str
    before: str
    after: str
    path: Tuple[Tuple[str, Optional[int]], ...]


@dataclass
class MutantResult:
    id: str
    module: str
    lineno: int
    col: int
    op: str
    before: str
    after: str
    status: str  # killed | survived | timeout | syntax_error | invalid
    returncode: Optional[int] = None
    detail: str = ""


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_workdir(workdir: Path, repo_root: Path) -> Path:
    resolved = workdir.resolve()
    repo_resolved = repo_root.resolve()
    if _is_subpath(resolved, repo_resolved) or _is_subpath(repo_resolved, resolved):
        raise ValueError(
            f"Refusing to use --workdir that is inside, equal to, or an ancestor of "
            f"the git repository root: {resolved} (repo root: {repo_resolved})"
        )
    allowed_roots = [Path("/tmp").resolve(), Path(tempfile.gettempdir()).resolve()]
    if any(resolved == root for root in allowed_roots):
        raise ValueError(
            f"Refusing to use temp root itself as --workdir (pass a subdirectory): {resolved}"
        )
    if not any(_is_subpath(resolved, root) for root in allowed_roots):
        raise ValueError(
            f"Refusing to use --workdir outside temp directories ({allowed_roots}): {resolved}"
        )
    return resolved


def _validate_module_path(
    module_rel: str,
    repo_root: Path,
    mutant_src_root: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Validate a module path cannot escape repo_root or the copied mutant tree."""
    raw = Path(module_rel)
    if not module_rel or raw.is_absolute() or ".." in raw.parts:
        raise ValueError(f"Invalid module path (absolute or traversal): {module_rel!r}")

    repo_resolved = repo_root.resolve()
    repo_module = (repo_root / raw).resolve()
    if repo_module == repo_resolved or not _is_subpath(repo_module, repo_resolved):
        raise ValueError(
            f"Module path escapes repo root: {module_rel!r} -> {repo_module} "
            f"(repo root: {repo_resolved})"
        )

    mutant_file: Optional[Path] = None
    if mutant_src_root is not None:
        mutant_root_resolved = mutant_src_root.resolve()
        rel = Path(*raw.parts[1:]) if raw.parts and raw.parts[0] == "src" else raw
        mutant_file = (mutant_root_resolved / rel).resolve()
        if mutant_file == mutant_root_resolved or not _is_subpath(
            mutant_file, mutant_root_resolved
        ):
            raise ValueError(
                f"Module path escapes copied mutant source root: {module_rel!r} -> "
                f"{mutant_file} (mutant root: {mutant_root_resolved})"
            )
    return repo_module, mutant_file


def _validate_output_path(output: str, repo_root: Path) -> Path:
    """Validate --output resolves to a .json file outside repo src/."""
    if not output or not output.strip():
        raise ValueError("--output must not be empty")
    raw = Path(output)
    resolved = raw.resolve()
    if raw.suffix.lower() != ".json" or resolved.suffix.lower() != ".json":
        raise ValueError(
            f"--output must resolve to a .json file (never .jsonl or .py): {raw}"
        )
    if resolved.exists() and resolved.is_dir():
        raise ValueError(f"--output must be a file path, not a directory: {resolved}")
    repo_src = (repo_root / "src").resolve()
    if _is_subpath(resolved, repo_src):
        raise ValueError(f"--output must not be inside repo src/: {resolved}")
    return resolved


def _safe_unparse(node: ast.AST) -> str:
    try:
        text = ast.unparse(node)
    except Exception:
        text = node.__class__.__name__
    return text.replace("\n", " ")[:120]


def _is_docstring_node(parent: Optional[ast.AST], node: ast.AST) -> bool:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return False
    return isinstance(parent, ast.Expr)


def _is_top_level_const_or_all(stack: List[Tuple[ast.AST, str, Optional[int]]]) -> bool:
    """True if inside a top-level constant assignment or `__all__` assignment."""
    for ancestor, _, _ in stack:
        if isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return False
    for ancestor, _, _ in stack:
        if isinstance(ancestor, ast.Assign):
            for target in ancestor.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    return True
            if all(isinstance(t, ast.Name) for t in ancestor.targets):
                return True
        if isinstance(ancestor, ast.AnnAssign):
            if isinstance(ancestor.target, ast.Name):
                return True
    return False


def _in_decorator(stack: List[Tuple[ast.AST, str, Optional[int]]]) -> bool:
    return any(field == "decorator_list" for _, field, _ in stack)


def _in_compare_or_subscript(stack: List[Tuple[ast.AST, str, Optional[int]]]) -> bool:
    for ancestor, field, _ in reversed(stack):
        if isinstance(ancestor, (ast.Compare, ast.Subscript, ast.Slice)):
            return True
        if isinstance(ancestor, (ast.Assign, ast.Return, ast.If, ast.While)):
            break
    return False


def _in_return_or_condition(stack: List[Tuple[ast.AST, str, Optional[int]]]) -> bool:
    for ancestor, field, _ in reversed(stack):
        if isinstance(ancestor, ast.Return) and field == "value":
            return True
        if isinstance(ancestor, (ast.If, ast.While, ast.IfExp)) and field == "test":
            return True
        if isinstance(ancestor, ast.stmt):
            break
    return False


def _guard_kind(node: ast.If) -> bool:
    if not node.body:
        return False
    first = node.body[0]
    return isinstance(first, (ast.Raise, ast.Return))


def _set_by_path(tree: ast.AST, path: Tuple[Tuple[str, Optional[int]], ...], new_node: ast.AST) -> None:
    cur: ast.AST = tree
    for field, idx in path[:-1]:
        val = getattr(cur, field)
        cur = val[idx] if idx is not None else val
    last_field, last_idx = path[-1]
    if last_idx is not None:
        getattr(cur, last_field)[last_idx] = new_node
    else:
        setattr(cur, last_field, new_node)


def _get_by_path(tree: ast.AST, path: Tuple[Tuple[str, Optional[int]], ...]) -> ast.AST:
    cur: ast.AST = tree
    for field, idx in path:
        val = getattr(cur, field)
        cur = val[idx] if idx is not None else val
    return cur


def _build_mutated_node(node: ast.AST, op: str) -> ast.AST:
    clone = copy.deepcopy(node)
    if op.startswith("cmp_") and isinstance(clone, ast.Compare):
        new_op_cls, _ = CMP_FLIPS[type(clone.ops[0])]
        clone.ops[0] = new_op_cls()
        return clone
    if op.startswith("bool_") and isinstance(clone, ast.BoolOp):
        new_op_cls, _ = BOOL_FLIPS[type(clone.op)]
        clone.op = new_op_cls()
        return clone
    if op == "unary_not_drop" and isinstance(clone, ast.UnaryOp) and isinstance(clone.op, ast.Not):
        return clone.operand
    if op.startswith("arith_") and isinstance(clone, ast.BinOp):
        new_op_cls, _ = BIN_FLIPS[type(clone.op)]
        clone.op = new_op_cls()
        return clone
    if op == "int_plus_one" and isinstance(clone, ast.Constant) and type(clone.value) is int:
        clone.value = clone.value + 1
        return clone
    if op == "int_minus_one" and isinstance(clone, ast.Constant) and type(clone.value) is int:
        clone.value = clone.value - 1
        return clone
    if op == "bool_const_flip" and isinstance(clone, ast.Constant) and type(clone.value) is bool:
        clone.value = not clone.value
        return clone
    if op == "guard_invert" and isinstance(clone, ast.If):
        if isinstance(clone.test, ast.UnaryOp) and isinstance(clone.test.op, ast.Not):
            clone.test = clone.test.operand
        else:
            clone.test = ast.UnaryOp(op=ast.Not(), operand=clone.test)
        return clone
    raise ValueError(f"Unsupported mutation op {op!r} for node {type(clone).__name__}")


def discover_mutants(
    module_rel: str, source: str, max_per_module: int, seed: int = DEFAULT_SEED
) -> List[MutantSite]:
    tree = ast.parse(source, filename=module_rel)
    candidates: List[Tuple[int, int, str, str, str, Tuple[Tuple[str, Optional[int]], ...]]] = []

    def walk(node: ast.AST, path: Tuple[Tuple[str, Optional[int]], ...], stack: List[Tuple[ast.AST, str, Optional[int]]]) -> None:
        parent = stack[-1][0] if stack else None
        lineno = getattr(node, "lineno", 0)
        col = getattr(node, "col_offset", 0)

        if path and not _in_decorator(stack):
            # 1. Comparison flips (first operator)
            if isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in CMP_FLIPS:
                _, op_name = CMP_FLIPS[type(node.ops[0])]
                mut = _build_mutated_node(node, op_name)
                candidates.append((lineno, col, op_name, _safe_unparse(node), _safe_unparse(mut), path))

            # 2. Boolean ops (and <-> or)
            elif isinstance(node, ast.BoolOp) and type(node.op) in BOOL_FLIPS:
                _, op_name = BOOL_FLIPS[type(node.op)]
                mut = _build_mutated_node(node, op_name)
                candidates.append((lineno, col, op_name, _safe_unparse(node), _safe_unparse(mut), path))

            # 3. Unary not drop
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                op_name = "unary_not_drop"
                mut = _build_mutated_node(node, op_name)
                candidates.append((lineno, col, op_name, _safe_unparse(node), _safe_unparse(mut), path))

            # 4. Arithmetic ops (+ <-> -, * <-> //)
            elif isinstance(node, ast.BinOp) and type(node.op) in BIN_FLIPS:
                _, op_name = BIN_FLIPS[type(node.op)]
                mut = _build_mutated_node(node, op_name)
                candidates.append((lineno, col, op_name, _safe_unparse(node), _safe_unparse(mut), path))

            # 5. Early return / raise guard flip
            elif isinstance(node, ast.If) and _guard_kind(node):
                op_name = "guard_invert"
                before_str = f"if {_safe_unparse(node.test)}:"
                mut = _build_mutated_node(node, op_name)
                after_str = f"if {_safe_unparse(mut.test)}:"
                candidates.append((lineno, col, op_name, before_str, after_str, path))

            # 6. True <-> False in return / condition expressions
            elif (
                isinstance(node, ast.Constant)
                and type(node.value) is bool
                and _in_return_or_condition(stack)
                and not _is_top_level_const_or_all(stack)
            ):
                op_name = "bool_const_flip"
                mut = _build_mutated_node(node, op_name)
                candidates.append((lineno, col, op_name, _safe_unparse(node), _safe_unparse(mut), path))

            # 7. Integer boundary tweaks in comparisons / indices / slices
            elif (
                isinstance(node, ast.Constant)
                and type(node.value) is int
                and not _is_docstring_node(parent, node)
                and not _is_top_level_const_or_all(stack)
                and _in_compare_or_subscript(stack)
            ):
                op_name = "int_plus_one" if node.value >= 0 else "int_minus_one"
                mut = _build_mutated_node(node, op_name)
                candidates.append((lineno, col, op_name, _safe_unparse(node), _safe_unparse(mut), path))

        for field, value in ast.iter_fields(node):
            if isinstance(value, ast.AST):
                walk(value, path + ((field, None),), stack + [(node, field, None)])
            elif isinstance(value, list):
                for idx, item in enumerate(value):
                    if isinstance(item, ast.AST):
                        walk(item, path + ((field, idx),), stack + [(node, field, idx)])

    walk(tree, (), [])
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    if 0 < max_per_module < len(candidates):
        # Give each occupied line range a turn, even when most sites are
        # clustered in one function. Redistribute unused slots without replacement.
        rng = random.Random(seed)
        first = candidates[0][0]
        span = candidates[-1][0] - first + 1
        buckets: Dict[int, List[int]] = {}
        for index, candidate in enumerate(candidates):
            bucket = (candidate[0] - first) * max_per_module // span
            buckets.setdefault(bucket, []).append(index)
        selected = {rng.choice(indices) for indices in buckets.values()}
        remaining = [i for i in range(len(candidates)) if i not in selected]
        selected.update(rng.sample(remaining, max_per_module - len(selected)))
        candidates = [candidates[i] for i in sorted(selected)]

    stem = Path(module_rel).stem
    mutants: List[MutantSite] = []
    for i, (lineno, col, op, before, after, path) in enumerate(candidates, start=1):
        mid = f"{stem}:L{lineno}:C{col}:{op}:{i}"
        mutants.append(
            MutantSite(
                id=mid,
                module=module_rel,
                lineno=lineno,
                col=col,
                op=op,
                before=before,
                after=after,
                path=path,
            )
        )
    return mutants


def apply_mutant_source(source: str, mutant: MutantSite) -> str:
    tree = ast.parse(source, filename=mutant.module)
    orig_node = _get_by_path(tree, mutant.path)
    mut_node = _build_mutated_node(orig_node, mutant.op)
    _set_by_path(tree, mutant.path, mut_node)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _install_import_hook(mutant_src_root: Path) -> Path:
    hook_dir = mutant_src_root.parent / "_hook"
    hook_dir.mkdir(parents=True, exist_ok=True)
    (hook_dir / "sitecustomize.py").write_text(
        textwrap.dedent(
            """\
            import importlib.abc
            import importlib.util
            import os
            from pathlib import Path
            import sys

            _root = Path(os.environ["TMT3_MUTANT_ROOT"]) / "tmt3"

            class _MutantFinder(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname != "tmt3" and not fullname.startswith("tmt3."):
                        return None
                    rel = Path(*fullname.split(".")[1:])
                    package = _root.joinpath(*rel.parts)
                    init = package / "__init__.py"
                    if init.is_file():
                        return importlib.util.spec_from_file_location(
                            fullname, init, submodule_search_locations=[str(package)]
                        )
                    module = _root.joinpath(*rel.parts).with_suffix(".py")
                    if module.is_file():
                        return importlib.util.spec_from_file_location(fullname, module)
                    return None

            sys.meta_path.insert(0, _MutantFinder())
            """
        ),
        encoding="utf-8",
    )
    return hook_dir


def _run_mutant(
    site: MutantSite,
    orig_source: str,
    mutant_src_root: Path,
    mutant_file: Path,
    python_exe: str,
    tests: Sequence[str],
    timeout_sec: int,
    cwd: Path,
    extra_pythonpath: Sequence[Path],
) -> MutantResult:
    mutant_root_resolved = mutant_src_root.resolve()
    mutant_resolved = mutant_file.resolve()
    if mutant_resolved == mutant_root_resolved or not _is_subpath(
        mutant_resolved, mutant_root_resolved
    ):
        raise ValueError(
            f"Refusing to mutate file outside copied mutant source root: {mutant_file} "
            f"(mutant root: {mutant_root_resolved})"
        )

    try:
        mutated_src = apply_mutant_source(orig_source, site)
        compile(mutated_src, str(mutant_file), "exec")
    except Exception as exc:
        return MutantResult(
            id=site.id,
            module=site.module,
            lineno=site.lineno,
            col=site.col,
            op=site.op,
            before=site.before,
            after=site.after,
            status="syntax_error",
            detail=f"{type(exc).__name__}: {exc}",
        )

    orig_bytes = mutant_file.read_bytes()
    try:
        mutant_file.write_text(mutated_src, encoding="utf-8")
        hook_dir = _install_import_hook(mutant_src_root)
        env = os.environ.copy()
        pp_parts = [str(hook_dir), str(mutant_src_root)] + [str(p) for p in extra_pythonpath]
        if env.get("PYTHONPATH"):
            pp_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        env["TMT3_MUTANT_ROOT"] = str(mutant_src_root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cmd = [python_exe, "-m", "pytest", "-q", "--no-header", "-x", *tests]
        try:
            # Verify that even a legacy test-side sys.path.insert(0, repo/src) cannot
            # redirect tmt3 imports away from the isolated mutant tree.
            if (mutant_src_root / "tmt3").is_dir():
                sanity = subprocess.run(
                    [python_exe, "-c", "import sys; sys.path.insert(0, %r); import tmt3.moe.router as m; print(m.__file__)" % str(_repo_root() / "src")],
                    cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, timeout=timeout_sec,
                )
                if sanity.returncode != 0 or not _is_subpath(Path(sanity.stdout.strip()), mutant_src_root):
                    return MutantResult(
                        id=site.id, module=site.module, lineno=site.lineno, col=site.col,
                        op=site.op, before=site.before, after=site.after, status="invalid",
                        returncode=sanity.returncode,
                        detail=f"mutant import shadowing sanity check failed: {sanity.stdout.strip()[:200]}",
                    )

            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode == 0:
                status = "survived"
            elif proc.returncode == 1:
                status = "killed"
            else:
                # pytest 2/3/4/5: interrupted, internal error, usage error
                # (e.g. missing test file), or no tests collected.
                status = "invalid"
            detail = (proc.stdout or "").strip().splitlines()[-1] if proc.stdout else ""
            return MutantResult(
                id=site.id,
                module=site.module,
                lineno=site.lineno,
                col=site.col,
                op=site.op,
                before=site.before,
                after=site.after,
                status=status,
                returncode=proc.returncode,
                detail=detail[:240],
            )
        except subprocess.TimeoutExpired:
            return MutantResult(
                id=site.id,
                module=site.module,
                lineno=site.lineno,
                col=site.col,
                op=site.op,
                before=site.before,
                after=site.after,
                status="timeout",
                detail=f"exceeded {timeout_sec}s",
            )
    finally:
        mutant_file.write_bytes(orig_bytes)


def _summarize(results: Sequence[MutantResult], seed: int = DEFAULT_SEED) -> Dict[str, object]:
    by_mod: Dict[str, List[MutantResult]] = {}
    for r in results:
        by_mod.setdefault(r.module, []).append(r)

    per_module: Dict[str, Dict[str, object]] = {}
    for mod, items in sorted(by_mod.items()):
        counts = Counter(r.status for r in items)
        denom = counts["killed"] + counts["survived"] + counts["timeout"]
        kill_rate = round(counts["killed"] / denom, 4) if denom else 0.0
        per_module[mod] = {
            "total": len(items),
            "killed": counts["killed"],
            "survived": counts["survived"],
            "timeout": counts["timeout"],
            "syntax_error": counts["syntax_error"],
            "invalid": counts["invalid"],
            "kill_rate": kill_rate,
        }

    total_counts = Counter(r.status for r in results)
    total_denom = total_counts["killed"] + total_counts["survived"] + total_counts["timeout"]
    overall_kill_rate = round(total_counts["killed"] / total_denom, 4) if total_denom else 0.0

    survivors = [
        {
            "id": r.id,
            "module": r.module,
            "lineno": r.lineno,
            "col": r.col,
            "op": r.op,
            "before": r.before,
            "after": r.after,
        }
        for r in results
        if r.status == "survived"
    ]

    return {
        "summary": {
            "seed": seed,
            "total": len(results),
            "killed": total_counts["killed"],
            "survived": total_counts["survived"],
            "timeout": total_counts["timeout"],
            "syntax_error": total_counts["syntax_error"],
            "invalid": total_counts["invalid"],
            "kill_rate": overall_kill_rate,
        },
        "per_module": per_module,
        "survivors": survivors,
        "results": [asdict(r) for r in results],
    }


def _run_self_test(python_exe: str, timeout_sec: int) -> int:
    tmpdir = Path(tempfile.mkdtemp(prefix="tmt3_mutant_selftest_"))
    try:
        src_root = tmpdir / "src"
        pkg_dir = src_root / "tiny_pkg"
        tests_dir = tmpdir / "tests"
        pkg_dir.mkdir(parents=True)
        tests_dir.mkdir(parents=True)
        (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

        mod_file = pkg_dir / "calc.py"
        mod_source = (
            "def is_positive(x: int) -> bool:\n"
            "    return x > 0\n"
            "\n"
            "def untested_add(a: int, b: int) -> int:\n"
            "    return a + b\n"
        )
        mod_file.write_text(mod_source, encoding="utf-8")

        test_file = tests_dir / "test_calc.py"
        test_file.write_text(
            "from tiny_pkg.calc import is_positive\n"
            "\n"
            "def test_is_positive():\n"
            "    assert is_positive(1) is True\n"
            "    assert is_positive(0) is False\n",
            encoding="utf-8",
        )

        mutants = discover_mutants("src/tiny_pkg/calc.py", mod_source, max_per_module=10)
        results: List[MutantResult] = []
        for site in mutants:
            results.append(
                _run_mutant(
                    site=site,
                    orig_source=mod_source,
                    mutant_src_root=src_root,
                    mutant_file=mod_file,
                    python_exe=python_exe,
                    tests=[str(test_file)],
                    timeout_sec=timeout_sec,
                    cwd=tmpdir,
                    extra_pythonpath=[],
                )
            )
        statuses = Counter(r.status for r in results)
        print(
            f"[self-test] total={len(results)} "
            f"killed={statuses['killed']} survived={statuses['survived']} "
            f"timeout={statuses['timeout']} syntax_error={statuses['syntax_error']}"
        )
        if statuses["killed"] < 1 or statuses["survived"] < 1:
            print("[self-test] FAIL: expected at least 1 killed and 1 survived mutant", file=sys.stderr)
            return 1
        mutant_tree = tmpdir / "shadow-mutant"
        repo_src = tmpdir / "repo-src"
        for root, value in ((mutant_tree, "mutant"), (repo_src, "repo")):
            module = root / "tmt3" / "moe"
            module.mkdir(parents=True)
            (root / "tmt3" / "__init__.py").write_text("", encoding="utf-8")
            (module / "__init__.py").write_text("", encoding="utf-8")
            (module / "router.py").write_text(f"VALUE = {value!r}\n", encoding="utf-8")
        hook_dir = _install_import_hook(mutant_tree)
        env = os.environ.copy()
        env["TMT3_MUTANT_ROOT"] = str(mutant_tree)
        env["PYTHONPATH"] = os.pathsep.join((str(hook_dir), str(mutant_tree)))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        shadow_check = subprocess.run(
            [python_exe, "-c", "import sys; sys.path.insert(0, %r); import tmt3.moe.router as m; print(m.VALUE, m.__file__)" % str(repo_src)],
            env=env, cwd=str(tmpdir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=timeout_sec,
        )
        if shadow_check.returncode != 0 or not shadow_check.stdout.startswith("mutant "):
            print(f"[self-test] FAIL: import shadowing check: {shadow_check.stdout.strip()}", file=sys.stderr)
            return 1
        print("[self-test] import shadowing check PASS")
        print("[self-test] PASS")
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic AST mutant runner for tmt-v3.")
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="Seed for stratified site sampling (default: %(default)s).",
    )
    parser.add_argument(
        "--modules",
        default=",".join(DEFAULT_MODULES),
        help="Comma-separated list of module paths relative to repo root.",
    )
    parser.add_argument(
        "--extra-tests",
        action="append",
        default=[],
        help="Extra test file(s) to run for each module (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--max-per-module",
        type=int,
        default=15,
        help="Maximum deterministic mutants to select per module (default: 15).",
    )
    parser.add_argument(
        "--workdir",
        default=DEFAULT_WORKDIR,
        help=f"Isolated temp directory for copied src/ (default: {DEFAULT_WORKDIR}).",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to invoke pytest with (default: sys.executable).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Per-mutant pytest timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Path to write JSON summary report (.json only, never .jsonl).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and print deterministic mutants without running pytest.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a tiny pure-stdlib self-test in /tmp and exit.",
    )
    return parser.parse_args(argv)


def _write_json_atomic(out_path: Path, payload: str) -> None:
    """Atomically write JSON via a sibling temp file + fsync + os.replace.

    Using a fresh temp file avoids truncating an existing inode (for example,
    when ``out_path`` is hard-linked to a file under ``repo_root/src``).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    repo_root = _repo_root()
    out_path: Optional[Path] = None
    if args.output:
        try:
            out_path = _validate_output_path(args.output, repo_root)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.self_test:
        return _run_self_test(args.python, args.timeout)

    modules = [m.strip() for m in args.modules.split(",") if m.strip()]
    extra_tests: List[str] = []
    for item in args.extra_tests:
        extra_tests.extend(t.strip() for t in item.split(",") if t.strip())

    module_paths: Dict[str, Path] = {}
    all_sites: List[MutantSite] = []
    for mod in modules:
        try:
            mod_path, _ = _validate_module_path(mod, repo_root)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if not mod_path.is_file():
            print(f"ERROR: module not found: {mod_path}", file=sys.stderr)
            return 2
        module_paths[mod] = mod_path
        source = mod_path.read_text(encoding="utf-8")
        sites = discover_mutants(mod, source, args.max_per_module, args.seed)
        all_sites.extend(sites)

    if args.dry_run:
        by_mod: Dict[str, List[MutantSite]] = {}
        for s in all_sites:
            by_mod.setdefault(s.module, []).append(s)
        for mod in modules:
            items = by_mod.get(mod, [])
            op_counts = Counter(s.op for s in items)
            print(f"{mod}: {len(items)} mutants {dict(sorted(op_counts.items()))}")
            for s in items:
                print(f"  {s.id}  [{s.before}] -> [{s.after}]")
        print(f"TOTAL: {len(all_sites)} mutants across {len(modules)} module(s) seed={args.seed}")
        return 0

    base_workdir = _validate_workdir(Path(args.workdir), repo_root)
    base_workdir.mkdir(parents=True, exist_ok=True)
    base_workdir = _validate_workdir(base_workdir, repo_root)
    # Create a fresh, uniquely owned directory; never rmtree a caller-provided path.
    workdir = _validate_workdir(
        Path(tempfile.mkdtemp(prefix="run-", dir=str(base_workdir))), repo_root
    )
    mutant_src_root = workdir / "src"
    shutil.copytree(repo_root / "src", mutant_src_root)

    # Extra safety check: never mutate anything inside repo_root.
    if _is_subpath(mutant_src_root, repo_root):
        raise RuntimeError(f"Safety check failed: {mutant_src_root} is inside {repo_root}")

    module_plan: List[Tuple[str, Path, Path]] = []
    for mod in modules:
        try:
            _, mutant_file = _validate_module_path(mod, repo_root, mutant_src_root)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        assert mutant_file is not None
        module_plan.append((mod, module_paths[mod], mutant_file))

    results: List[MutantResult] = []
    for mod, mod_path, mutant_file in module_plan:
        orig_source = mod_path.read_text(encoding="utf-8")
        tests = list(DEFAULT_MODULE_TESTS.get(mod, [])) + extra_tests
        mod_sites = [s for s in all_sites if s.module == mod]
        if not tests:
            for s in mod_sites:
                results.append(
                    MutantResult(
                        id=s.id,
                        module=s.module,
                        lineno=s.lineno,
                        col=s.col,
                        op=s.op,
                        before=s.before,
                        after=s.after,
                        status="invalid",
                        detail="no tests mapped for module",
                    )
                )
            continue

        for s in mod_sites:
            res = _run_mutant(
                site=s,
                orig_source=orig_source,
                mutant_src_root=mutant_src_root,
                mutant_file=mutant_file,
                python_exe=args.python,
                tests=tests,
                timeout_sec=args.timeout,
                cwd=repo_root,
                extra_pythonpath=[],
            )
            results.append(res)
            print(f"[{res.status}] {res.id}")

    report = _summarize(results, args.seed)
    if out_path is not None:
        _write_json_atomic(out_path, json.dumps(report, indent=2) + "\n")
        print(f"Wrote JSON report to {out_path}")

    s = report["summary"]
    print(
        f"SUMMARY: seed={args.seed} total={s['total']} killed={s['killed']} survived={s['survived']} "
        f"timeout={s['timeout']} syntax_error={s['syntax_error']} "
        f"invalid={s['invalid']} kill_rate={s['kill_rate']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
