# AST mutation report — Round 2 (2026-12-29)

The deterministic AST mutation campaign covered 15 mutants each in `experts.py`,
`cl/data.py`, `cl/eval.py`, and `moe/serving.py`. The baseline used the mapped
existing tests in `tools/run_ast_mutants.py`. The post-hardening run also ran
`tests/test_mutation_hardening_r2.py` for every mutant.

| Module | Total | Baseline killed | Baseline survived | Baseline timeout | Baseline syntax_error | Baseline invalid | Baseline kill rate | Post killed | Post survived | Post timeout | Post syntax_error | Post invalid | Post kill rate | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `src/tmt3/moe/experts.py` | 15 | 11 | 4 | 0 | 0 | 0 | 73.33% | 15 | 0 | 0 | 0 | 0 | 100.00% | +26.67 pp |
| `src/tmt3/cl/data.py` | 15 | 0 | 15 | 0 | 0 | 0 | 0.00% | 9 | 6 | 0 | 0 | 0 | 60.00% | +60.00 pp |
| `src/tmt3/cl/eval.py` | 15 | 4 | 11 | 0 | 0 | 0 | 26.67% | 15 | 0 | 0 | 0 | 0 | 100.00% | +73.33 pp |
| `src/tmt3/moe/serving.py` | 15 | 10 | 5 | 0 | 0 | 0 | 66.67% | 15 | 0 | 0 | 0 | 0 | 100.00% | +33.33 pp |
| **Total** | **60** | **25** | **35** | **0** | **0** | **0** | **41.67%** | **54** | **6** | **0** | **0** | **0** | **90.00%** | **+48.33 pp** |

Kill rate is `killed / (killed + survived + timeout)`; delta is the post rate
minus baseline in percentage points. The runner's import-shadowing sanity check
passed for mutant runs; both reports have `invalid=0`.

## Remaining survivors

All six post-hardening survivors are in `src/tmt3/cl/data.py`:

| Line | Mutation | Assessment |
| ---: | --- | --- |
| 89 | `n_train < 1` → `n_train <= 1` | Equivalent: either condition assigns `n_train = 1` when `n_train` is 1. |
| 89 | integer `1` → `2` in `n_train < 1` | Equivalent: when this branch is entered, both versions assign `n_train = 1`. |
| 91 | `len(docs) > 1` → `len(docs) >= 1` | Equivalent under the validated split: for one document, `n_train < len(docs)`, so the other conjunct is false; for larger corpora the comparison is unchanged. |
| 91 | integer `1` → `2` in `len(docs) - 1` | Uncovered, but unreachable for valid fractions: `floor(len(docs) * train_fraction)` is strictly below `len(docs)`, so this branch cannot execute. |
| 91 | `n_train >= len(docs)` → `n_train > len(docs)` | Equivalent on valid inputs: the condition is unreachable because `train_fraction < 1` and the training count is floored. |
| 92 | `len(docs) - 1` → `len(docs) + 1` | Uncovered, but unreachable for valid fractions for the same reason: the clamp branch on line 91 cannot execute. |

The Round 2 hardening tests pass on clean source. **0 real `src/` bugs found.**
`git diff -- src/` was empty after both mutation runs; the runner mutates only
copies under `/tmp`.

## Mac M4 serving fuzz verification

Command: `PY=/tmp/tmt3_swarm_wt/.venv/bin/python; $PY -m pytest -v tests/test_fuzz_core_serving.py tests/test_mutation_hardening_r2.py`

| Test file | Passed | Failed | Result |
| --- | ---: | ---: | --- |
| `tests/test_fuzz_core_serving.py` | 45 | 0 | PASS |
| `tests/test_mutation_hardening_r2.py` | 4 | 0 | PASS |
| **Total** | **49** | **0** | **PASS (0.95s)** |

Test-only fixes: use `st.just(16)` for the fixed Hypothesis argument; pass a
malformed centroid through `ExpertPackage.from_dict` because `_package()` takes
no keyword arguments; and exercise `backoff_delay` on `SyncQueue`, which owns
the backoff settings and method. **0 real `src/` bugs found.**

Review verdict: local review found no tautological assertions, missing bounds,
or problematic mocks; an independent cross-model review was not performed in
this worker environment.
