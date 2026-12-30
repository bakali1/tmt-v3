# Fuzz and mutation report — 2026-12-29

## Pytest results

Command: `/tmp/tmt3_swarm_wt/.venv/bin/python -m pytest -q tests/test_eval_v2plus.py tests/test_fuzz_moe_cl.py tests/test_fuzz_caches_dispatch.py tests/test_fuzz_tools_manifests.py tests/test_mutation_hardening.py`

| Test file | Passed | Failed | Result |
|---|---:|---:|---|
| `test_eval_v2plus.py` | 13 | 0 | PASS |
| `test_fuzz_moe_cl.py` | 11 | 0 | PASS |
| `test_fuzz_caches_dispatch.py` | 4 | 0 | PASS |
| `test_fuzz_tools_manifests.py` | 12 | 0 | PASS |
| `test_mutation_hardening.py` | 6 | 0 | PASS |
| `test_run_ast_mutants_safety.py` | 6 | 0 | PASS |
| **Total** | **52** | **0** | **PASS** |

The fuzz test fixes cover non-leaf gradient assertions, invalid LoRA target names, floating-point comparisons, generated text with line breaks, empty post-fence output, and manifest line parsing. No real `src/` defect was found.

## AST mutation results

Each module selected 15 deterministic mutants. Kill rates use `killed / (killed + survived + timeout)`; `syntax_error` and `invalid` (sanity-check failure) statuses are excluded and reported separately (both were `0` in all runs). Delta is post-hardening minus baseline in percentage points.

| Module | Total | Baseline killed / survived / timeout / syntax_error | Baseline rate | Post killed / survived / timeout / syntax_error | Post rate | Delta |
|---|---:|---:|---:|---:|---:|---:|
| `src/tmt3/moe/router.py` | 15 | 13 / 2 / 0 / 0 | 86.67% | 13 / 0 / 2 / 0 | 86.67% | 0.00 pp |
| `src/tmt3/moe/package.py` | 15 | 10 / 5 / 0 / 0 | 66.67% | 15 / 0 / 0 / 0 | 100.00% | +33.33 pp |
| `src/tmt3/eval/ce_ruler.py` | 15 | 10 / 5 / 0 / 0 | 66.67% | 12 / 0 / 3 / 0 | 80.00% | +13.33 pp |
| `src/tmt3/cl/t0_cache.py` | 15 | 12 / 3 / 0 / 0 | 80.00% | 15 / 0 / 0 / 0 | 100.00% | +20.00 pp |
| **Total** | **60** | **45 / 15 / 0 / 0** | **75.00%** | **55 / 0 / 5 / 0** | **91.67%** | **+16.67 pp** |

The latest `ce_ruler.py` recheck used a 120-second per-mutant timeout and reported 12 killed, 0 survived, 3 timeout, 0 syntax errors, and 0 invalid. The three line 235 mutants were killed, including the 1-byte `TableByteModel.logprobs(b'a')` regression test. Three other mutants timed out in the CPU-only environment. Router and package counts are from the completed portion of the 45-second four-module run; cache counts are from the previously completed post-hardening R1 run. The table records the latest available per-module counts, with timeout settings noted here.

Baseline JSON: `/tmp/tmt3_mutants_s304b_baseline.json`. Post-hardening JSON: `/tmp/tmt3_mutants_s304b_after.json`.

## Runner shadowing fix

The previous baseline had 60/60 survivors because test modules prepend repository `src/` to `sys.path`, ahead of the runner's `PYTHONPATH`. `tools/run_ast_mutants.py` now creates a small `_hook/sitecustomize.py` for each run. It inserts a `MetaPathFinder` at index 0 and maps every `tmt3` import directly to the copied mutant tree, so later `sys.path` changes cannot redirect those imports. The hook directory and mutant source lead `PYTHONPATH`; `PYTHONDONTWRITEBYTECODE=1` is preserved. Before each mutant test process, the runner performs an import check that explicitly prepends repository `src/` and confirms `tmt3.moe.router.__file__` resolves inside the mutant tree. `--self-test` includes the same shadowing scenario and passes.

## Validation and source safety

- `tools/run_ast_mutants.py --self-test`: PASS (2 killed, 1 survived; import shadowing check PASS).
- **Pytest breakdown:** `25 passed` on the 3 focused non-Hypothesis files (`test_eval_v2plus.py`: 13, `test_mutation_hardening.py`: 6, `test_run_ast_mutants_safety.py`: 6); `27 passed` on the 3 Hypothesis fuzz files (`test_fuzz_moe_cl.py`: 11, `test_fuzz_caches_dispatch.py`: 4, `test_fuzz_tools_manifests.py`: 12); **`52 passed, 0 failed`** combined across all 6 files on `archlinux`.
- Bash 3.2-compatible temporary secret scan: PASS (`check_secrets: OK`). `tools/check_secrets.sh` was not modified.
- `git diff -- src/` was empty; mutant edits ran only in `/tmp` copies.

## V1-PR63-67 safety follow-up

PR #67 (`9ef0fcd` + `b0c8477`) adds AST mutant runner safety checks (including atomic sibling-temp JSON output blocking the hard-link bypass) and mutation hardening tests. `tests/test_run_ast_mutants_safety.py` has 6 tests (`25 passed` across the 3 focused non-Hypothesis files: 13 eval + 6 hardening + 6 safety; `27 passed` across the 3 Hypothesis fuzz files; **`52 passed, 0 failed`** combined across all 6 files on `archlinux`). `tools/run_ast_mutants.py --self-test` passed (2 killed, 1 survived, 0 timeout, 0 syntax errors; import shadowing check PASS). The post-hardening R1 recheck did not confirm 60/60 in this environment: the `ce_ruler.py` run reported **12 killed / 0 survived / 3 timeout / 0 syntax errors**, with `invalid=0`. The full four-module rerun was stopped after it exceeded the quick-run window; its completed router result was **13 killed / 0 survived / 2 timeout / 0 syntax errors**, and package was **15 / 0 / 0 / 0**. The existing cache result remains **15 / 0 / 0 / 0**.

`git diff 90d1e1b9..HEAD -- src/` was empty, and `bash tools/check_secrets.sh` passed.
