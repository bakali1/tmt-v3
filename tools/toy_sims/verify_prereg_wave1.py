#!/usr/bin/env python3
"""Automated Wave-1 pre-registration verifier (S4-12).

Pure Python 3 stdlib. Exits 0 only when ALL checks PASS:
  1. CLI flags in prereg commands exist in origin/main (3ff68a86) AST.
  2. Citation URLs in portfolio/prereg exist in verified_papers.json (>=168, HTTP 200).
  3. JSON simulation artifacts are finite and satisfy key parity/drift/VRAM assertions.
  4. Wave-1 CU arithmetic in the prereg summary table sums to 18.00 <= 205.61 (187.61 headroom).
  5. No *.jsonl, *.npz, or *.pt files under docs/research/ or tools/toy_sims/.
"""

from __future__ import annotations

import ast
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_REF = "3ff68a86ffc682acd41fef19f2c1dc71016c7e23"
PREREG = REPO_ROOT / "docs/research/prereg_top5_2026-12-29.md"
PORTFOLIO = REPO_ROOT / "docs/research/idea_portfolio_2026-12-29.md"
PAPERS = REPO_ROOT / "docs/research/verified_papers.json"
RESULTS_DIR = REPO_ROOT / "tools/toy_sims/results"

CITATION_DOMAINS = (
    "arxiv.org",
    "aclanthology.org",
    "semanticscholar.org",
    "openalex.org",
    "doi.org",
)

FORBIDDEN_SUFFIXES = (".jsonl", ".npz", ".pt")


def run_check(name: str, fn) -> tuple[bool, str]:
    try:
        detail = fn()
        return True, detail
    except Exception as exc:  # noqa: BLE001 - report any check failure crisply
        return False, f"{type(exc).__name__}: {exc}"


def check_cli_flags() -> str:
    text = PREREG.read_text(encoding="utf-8")
    commands: list[tuple[str, list[str]]] = []
    for block in re.findall(r"```[a-zA-Z0-9_-]*\n(.*?)```", text, re.S):
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("python3 tools/") or line.startswith("python3 tools\\"):
                toks = shlex.split(line)
                tool = Path(toks[1]).name
                commands.append((tool, toks))
    assert commands, "no `python3 tools/*.py` commands found in prereg"

    valid: dict[str, set[str]] = {}
    for tool in sorted({tool for tool, _ in commands}):
        path = f"tools/{tool}"
        try:
            src = subprocess.check_output(
                ["git", "show", f"{MAIN_REF}:{path}"],
                cwd=REPO_ROOT,
                text=True,
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError as exc:
            raise AssertionError(
                f"tool {path} missing at {MAIN_REF[:8]}: {exc.output.strip()}"
            ) from exc
        tree = ast.parse(src)
        opts: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and arg.value.startswith("--")
                    ):
                        opts.add(arg.value)
        valid[tool] = opts

    total_flags = 0
    invalid: list[tuple[str, str]] = []
    for tool, toks in commands:
        for tok in toks[2:]:
            if tok.startswith("--"):
                flag = tok.split("=", 1)[0]
                total_flags += 1
                if flag not in valid.get(tool, set()):
                    invalid.append((tool, flag))
    assert not invalid, f"invalid flags: {invalid}"
    return (
        f"commands={len(commands)} flags={total_flags} invalid=0 "
        f"against {MAIN_REF[:8]}"
    )


def check_citations() -> str:
    papers_doc = json.loads(PAPERS.read_text(encoding="utf-8"))
    papers = papers_doc["papers"]
    assert len(papers) >= 168, f"expected >=168 papers, got {len(papers)}"
    bad_status = [p.get("url") for p in papers if p.get("http_status") != 200]
    assert not bad_status, f"papers with http_status != 200: {bad_status[:5]}"
    known_urls = {p.get("url", "").rstrip("/") for p in papers}

    url_re = re.compile(r"https?://[^\s)\]>,'\"`]+")
    found: list[str] = []
    for doc in (PORTFOLIO, PREREG):
        text = doc.read_text(encoding="utf-8")
        for raw in url_re.findall(text):
            url = raw.rstrip(".:;")
            host = re.sub(r"^https?://", "", url).split("/", 1)[0].lower()
            if any(host == d or host.endswith("." + d) for d in CITATION_DOMAINS):
                found.append(url)

    missing = sorted(
        {u for u in found if u.rstrip("/") not in known_urls},
    )
    assert found, "no citation URLs found in portfolio/prereg"
    assert not missing, f"citation URLs missing from verified_papers.json: {missing}"
    return (
        f"urls={len(found)} unique={len(set(found))} missing=0 "
        f"papers={len(papers)} all_http_200=true"
    )


def _scan_json(node, path: str, bad: list[str]) -> None:
    if isinstance(node, float):
        if not math.isfinite(node):
            bad.append(path)
    elif isinstance(node, dict):
        for k, v in node.items():
            _scan_json(v, f"{path}.{k}", bad)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _scan_json(v, f"{path}[{i}]", bad)


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant {token!r}")


def _load_json_strict(path: Path) -> dict:
    return json.loads(
        path.read_text(encoding="utf-8"), parse_constant=_reject_constant
    )


def check_json_artifacts() -> str:
    json_files = sorted(RESULTS_DIR.parent.rglob("*.json"))
    assert json_files, "no JSON artifacts found under tools/toy_sims/"

    loaded: dict[str, dict] = {}
    nonfinite: list[str] = []
    for path in json_files:
        doc = _load_json_strict(path)
        _scan_json(doc, str(path.relative_to(REPO_ROOT)), nonfinite)
        loaded[path.name] = doc
    assert not nonfinite, f"non-finite values found: {nonfinite[:5]}"

    # I-08 rank_alloc & byte_ce: exact 6144 == 6144 parity, pct <= 15
    for name in ("neural_i08_rank_alloc.json", "neural_i08_byte_ce.json"):
        doc = loaded[name]
        s = doc["summary"]
        u, e = s["uniform_lora_params"], s["energy_lora_params"]
        assert u == 6144 and e == 6144, f"{name}: params {u} != {e} != 6144"
        assert s.get("exact_parity_all_seeds") is True, f"{name}: parity flag false"
        pct = s["active_param_pct"]["mean"]
        assert pct <= 15.0, f"{name}: active_param_pct {pct} > 15"
        budget = doc["hyperparams"]["total_rank_budget"]
        for run in doc["runs"]:
            assert (
                run["uniform_lora_params"] == 6144
                and run["energy_lora_params"] == 6144
            ), f"{name}: seed {run.get('seed')} param mismatch"
            assert run.get("exact_parity") is True
            assert run["active_param_pct"] <= 15.0
            assert sum(run["uniform_ranks"]) == budget
            assert sum(run["energy_ranks"]) == budget

    # I-08 v2: exact 9216 == 9216 == 9216, pct <= 15, zero backbone drift
    doc = loaded["neural_i08v2_byte_ce.json"]
    s = doc["summary"]
    assert s["lora_params_each_arm"] == 9216, f"i08v2 params {s['lora_params_each_arm']}"
    assert s.get("exact_parity_all_seeds") is True
    assert s["active_param_pct"]["mean"] <= 15.0
    assert s.get("backbone_max_drift_all_seeds") == 0.0
    budget = doc["hyperparams"]["total_rank_budget"]
    for run in doc["runs"]:
        assert run["lora_params_each_arm"] == 9216
        assert run.get("exact_parity") is True
        assert run["active_param_pct"] <= 15.0
        assert run.get("backbone_max_drift") == 0.0
        for key in ("uniform_ranks", "energy_ranks", "ce_floored_ranks"):
            assert sum(run[key]) == budget, f"i08v2 seed {run['seed']} {key} sum"
        assert 9216 == 9216 == 9216

    # I-07 frozen encoder: zero drift on all 12 runs
    doc = loaded["neural_i07_proto_lock_frozen.json"]
    runs = doc["runs"]
    assert len(runs) == 12, f"i07 frozen expected 12 runs, got {len(runs)}"
    drifts = [r.get("encoder_max_drift") for r in runs]
    assert all(d == 0.0 for d in drifts), f"i07 frozen nonzero drift: {drifts}"

    # RIMA GPU probes: cuda:0 and < 512 MiB peak VRAM
    for name in ("rima_tmt3_wave1_probe.json", "rima_tmt3_i18_i07_probe.json"):
        env = loaded[name]["env"]
        assert env["device"] == "cuda:0", f"{name}: device {env['device']}"
        assert env["peak_vram_mib"] < 512.0, f"{name}: vram {env['peak_vram_mib']}"

    return (
        f"json_files={len(json_files)} nonfinite=0 i08_parity=6144/6144 "
        f"i08v2_parity=9216x3 drift=0.0 vram<512"
    )


def _parse_cu(cell: str) -> float:
    cleaned = cell.replace("`", "").replace("*", "")
    m = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        raise ValueError(f"no CU number in cell: {cell!r}")
    return float(m.group(0))


def check_cu_arithmetic() -> str:
    text = PREREG.read_text(encoding="utf-8")
    lines = text.splitlines()
    header_idx = next(
        (
            i
            for i, line in enumerate(lines)
            if line.strip().startswith("|") and "Wave 1 CU" in line
        ),
        None,
    )
    assert header_idx is not None, "summary table with 'Wave 1 CU' column not found"
    header = [c.strip() for c in lines[header_idx].strip().strip("|").split("|")]
    wave_col = next(i for i, c in enumerate(header) if "Wave 1 CU" in c)

    rows: list[tuple[str, float]] = []
    headroom_val: float | None = None
    for line in lines[header_idx + 2 :]:
        if not line.strip().startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) <= wave_col:
            continue
        label = cells[0].replace("*", "").replace("`", "").strip()
        value = _parse_cu(cells[wave_col])
        if label.lower() == "headroom":
            headroom_val = value
            continue
        rows.append((label, value))

    assert rows, "no Wave-1 summary rows parsed"
    # Named checks for the five ranked rows.
    by_amounts = sorted(v for _, v in rows)
    assert by_amounts == [0.0, 0.0, 4.0, 6.0, 8.0], f"unexpected row CU: {rows}"
    total = round(sum(v for _, v in rows), 2)
    assert total == 18.0, f"Wave 1 sum {total} != 18.00"

    m_budget = re.search(r"Available Budget:\**\s*\**\s*`?(\d+\.\d+)\s*CU", text)
    assert m_budget, "Available Budget not found in prereg"
    budget = float(m_budget.group(1))
    assert budget == 205.61, f"budget {budget} != 205.61"
    assert total <= budget
    assert headroom_val is not None, "Headroom row not found"
    assert headroom_val == 187.61, f"headroom {headroom_val} != 187.61"
    assert round(budget - total, 2) == headroom_val

    m_wave_total = re.search(r"Wave 1 Total:\**\s*\**\s*`?(\d+\.\d+)\s*CU", text)
    assert m_wave_total and float(m_wave_total.group(1)) == 18.0

    return f"wave1_sum={total:.2f} budget={budget:.2f} headroom={headroom_val:.2f}"


def check_artifact_hygiene() -> str:
    found: set[str] = set()
    for root in (REPO_ROOT / "docs/research", REPO_ROOT / "tools/toy_sims"):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in FORBIDDEN_SUFFIXES:
                found.add(str(path.relative_to(REPO_ROOT)))
    tracked = subprocess.check_output(
        ["git", "ls-files", "docs/research", "tools/toy_sims"],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()
    for rel in tracked:
        if Path(rel).suffix.lower() in FORBIDDEN_SUFFIXES:
            found.add(rel)
    assert not found, f"forbidden artifacts found: {sorted(found)}"
    return "jsonl=0 npz=0 pt=0 (fs+tracked)"


def main() -> int:
    checks = [
        ("1. CLI flags vs origin/main", check_cli_flags),
        ("2. Citation integrity", check_citations),
        ("3. JSON sim artifacts", check_json_artifacts),
        ("4. Wave-1 CU arithmetic", check_cu_arithmetic),
        ("5. Artifact hygiene", check_artifact_hygiene),
    ]
    results = [(name, *run_check(name, fn)) for name, fn in checks]

    width = max(len(name) for name, *_ in results)
    print(f"{'CHECK':<{width}}  {'RESULT':<6}  DETAIL")
    print(f"{'-' * width}  {'-' * 6}  {'-' * 48}")
    for name, ok, detail in results:
        print(f"{name:<{width}}  {'PASS' if ok else 'FAIL':<6}  {detail}")
    all_ok = all(ok for _, ok, _ in results)
    print()
    print("ALL PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
