# Fuzz and mutation report — 2026-12-29

## Pytest results

Command: `/tmp/tmt3_swarm_wt/.venv/bin/python -m pytest -q tests/test_eval_v2plus.py tests/test_fuzz_moe_cl.py tests/test_fuzz_caches_dispatch.py tests/test_fuzz_tools_manifests.py tests/test_mutation_hardening.py`

| Test file | Passed | Failed | Result |
|---|---:|---:|---|
| `test_eval_v2plus.py` | 12 | 0 | PASS |
| `test_fuzz_moe_cl.py` | 11 | 0 | PASS |
| `test_fuzz_caches_dispatch.py` | 4 | 0 | PASS |
| `test_fuzz_tools_manifests.py` | 12 | 0 | PASS |
| `test_mutation_hardening.py` | 6 | 0 | PASS |
| **Total** | **45** | **0** | **PASS** |

The fuzz test fixes cover non-leaf gradient assertions, invalid LoRA target names, floating-point comparisons, generated text with line breaks, empty post-fence output, and manifest line parsing. No real `src/` defect was found.

## AST mutation results

Each module selected 15 deterministic mutants. Kill rates use `killed / (killed + survived + timeout)`; `syntax_error` and `invalid` (sanity-check failure) statuses are excluded and reported separately (both were `0` in all runs). Delta is post-hardening minus baseline in percentage points.

| Module | Total | Baseline killed / survived / timeout / syntax_error | Baseline rate | Post killed / survived / timeout / syntax_error | Post rate | Delta |
|---|---:|---:|---:|---:|---:|---:|
| `src/tmt3/moe/router.py` | 15 | 13 / 2 / 0 / 0 | 86.67% | 15 / 0 / 0 / 0 | 100.00% | +13.33 pp |
| `src/tmt3/moe/package.py` | 15 | 10 / 5 / 0 / 0 | 66.67% | 15 / 0 / 0 / 0 | 100.00% | +33.33 pp |
| `src/tmt3/eval/ce_ruler.py` | 15 | 10 / 5 / 0 / 0 | 66.67% | 14 / 1 / 0 / 0 | 93.33% | +26.67 pp |
| `src/tmt3/cl/t0_cache.py` | 15 | 12 / 3 / 0 / 0 | 80.00% | 15 / 0 / 0 / 0 | 100.00% | +20.00 pp |
| **Total** | **60** | **45 / 15 / 0 / 0** | **75.00%** | **59 / 1 / 0 / 0** | **98.33%** | **+23.33 pp** |

The one remaining survivor is `ce_ruler.py` line 235 (`n == 0` changed to `n == 1`). For empty input, both branches return an empty `(0, VOCAB)` array, so this selected mutant is behaviorally equivalent for the covered contract.

Baseline JSON: `/tmp/tmt3_mutants_s304b_baseline.json`. Post-hardening JSON: `/tmp/tmt3_mutants_s304b_after.json`.

## Runner shadowing fix

The previous baseline had 60/60 survivors because test modules prepend repository `src/` to `sys.path`, ahead of the runner's `PYTHONPATH`. `tools/run_ast_mutants.py` now creates a small `_hook/sitecustomize.py` for each run. It inserts a `MetaPathFinder` at index 0 and maps every `tmt3` import directly to the copied mutant tree, so later `sys.path` changes cannot redirect those imports. The hook directory and mutant source lead `PYTHONPATH`; `PYTHONDONTWRITEBYTECODE=1` is preserved. Before each mutant test process, the runner performs an import check that explicitly prepends repository `src/` and confirms `tmt3.moe.router.__file__` resolves inside the mutant tree. `--self-test` includes the same shadowing scenario and passes.

## Validation and source safety

- `tools/run_ast_mutants.py --self-test`: PASS (2 killed, 1 survived; import shadowing check PASS).
- Five requested pytest suites: **45 passed, 0 failed**.
- Bash 3.2-compatible temporary secret scan: PASS (`check_secrets: OK`). `tools/check_secrets.sh` was not modified.
- `git diff -- src/` was empty; mutant edits ran only in `/tmp` copies.
