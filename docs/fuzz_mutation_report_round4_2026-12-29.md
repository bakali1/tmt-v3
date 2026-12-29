# Fuzz & AST Mutation Testing Report — Round 4 (2026-12-29)

- **Branch**: `wip/swarm-s3-07b-mutants-r4`
- **Host / Device**: `rima`, CPU-only (`CUDA_VISIBLE_DEVICES=""`)
- **Python**: `/home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python` (`PYTHONPATH=src:tools:tests`)
- **Modules tested** (`15` AST mutants each, `60` total):
  - `src/tmt3/config.py`
  - `src/tmt3/consolidate/sync.py`
  - `src/tmt3/train/tracer.py`
  - `src/tmt3/core/rope.py`
- **Hardening suite**: `tests/test_mutation_hardening_r4.py`
- **Source integrity**: `src/` remained **100% untouched** (`git diff -- src/` is empty).

## Round 4 Runner Speed Fix

In `tools/run_ast_mutants.py`, test ordering was flipped from:

```python
tests = list(DEFAULT_MODULE_TESTS.get(mod, [])) + extra_tests
```

to:

```python
tests = extra_tests + list(DEFAULT_MODULE_TESTS.get(mod, []))
```

so the fast hardening tests (`tests/test_mutation_hardening_r4.py`) execute first and kill mutants quickly before falling back to slower default suites such as `tests/test_tracer.py`. The 4 Round-4 `DEFAULT_MODULE_TESTS` entries were kept intact.

## Exact Per-Module Mutation Results

Artifacts: `/tmp/tmt3_mutants_r4_baseline.json` (baseline) and `/tmp/tmt3_mutants_r4_after.json` (post-hardening, `--timeout 45`).

| Module | Total | Base Killed | Base Survived | Base Timeout | Syntax Err | Invalid | Baseline Kill Rate | After Killed | After Survived | After Timeout | Post-Hardening Kill Rate | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `src/tmt3/config.py` | 15 | 10 | 5 | 0 | 0 | 0 | 66.67% (`10/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +5 (+33.33 pp) |
| `src/tmt3/consolidate/sync.py` | 15 | 14 | 1 | 0 | 0 | 0 | 93.33% (`14/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +1 (+6.67 pp) |
| `src/tmt3/train/tracer.py` | 15 | 7 | 0 | 8 | 0 | 0 | 46.67% (`7/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +8 (+53.33 pp) |
| `src/tmt3/core/rope.py` | 15 | 5 | 10 | 0 | 0 | 0 | 33.33% (`5/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +10 (+66.67 pp) |
| **Total** | **60** | **36** | **16** | **8** | **0** | **0** | **60.00% (`36/60`)** | **60** | **0** | **0** | **100.00% (`60/60`)** | **+24 (+40.00 pp)** |

## Survivor Classification

- **Post-hardening survivors**: `0` (`0` equivalent, `0` unreachable, `0` uncovered/timeout).
- **Baseline survivors & timeouts resolved by `tests/test_mutation_hardening_r4.py`**:
  - `src/tmt3/config.py` (`5` uncovered): `L93 bool_const_flip`, `L108 guard_invert / bool_or_to_and / unary_not_drop`, `L152 bool_const_flip`.
  - `src/tmt3/consolidate/sync.py` (`1` uncovered): `L164 cmp_gte_to_gt`.
  - `src/tmt3/core/rope.py` (`10` uncovered): `L46 guard_invert / unary_not_drop`, `L88 cmp_lt_to_lte / int_plus_one`, `L90 cmp_lt_to_lte / int_plus_one`, `L92 bool_or_to_and / cmp_lte_to_lt / int_plus_one`, `L98 arith_mul_to_floordiv`.
  - `src/tmt3/train/tracer.py` (`8` timeout in baseline): killed cleanly within `--timeout 45` once `extra_tests` ran before `tests/test_tracer.py`.

## Cumulative Rounds 1–4 Summary

| Round | Modules | Baseline | Post-Hardening | Delta |
| --- | ---: | ---: | ---: | ---: |
| Round 1 | 4 | 45/60 (75.00%) | 59/60 (98.33%) | +14 (+23.33 pp) |
| Round 2 | 4 | 25/60 (41.67%) | 54/60 (90.00%) | +29 (+48.33 pp) |
| Round 3 | 4 | 47/60 (78.33%) | 60/60 (100.00%) | +13 (+21.67 pp) |
| Round 4 | 4 | 36/60 (60.00%) | 60/60 (100.00%) | +24 (+40.00 pp) |
| **Cumulative (R1–R4)** | **16** | **153/240 (63.75%)** | **233/240 (97.08%)** | **+80 (+33.33 pp)** |

## Pytest Verification on `rima` CPU

### `tests/test_mutation_hardening_r4.py`

```text
...................                                                      [100%]
```

Result: **19 passed** (exit code 0).

### `tests/test_fuzz_config_sync_tracer.py` (from `origin/wip/swarm-s3-07a-fuzz-r4`)

Fetched via `git show origin/wip/swarm-s3-07a-fuzz-r4:tests/test_fuzz_config_sync_tracer.py > /tmp/test_fuzz_config_sync_tracer.py` and executed unmodified with `pytest -rs`:

```text
============================= test session starts ==============================
platform linux -- Python 3.12.16, pytest-9.2.0, pluggy-1.7.0
rootdir: /tmp
collecting ... collected 0 items / 1 skipped

=========================== short test summary info ============================
SKIPPED [1] ../../../../../tmp/test_fuzz_config_sync_tracer.py:31: could not import 'hypothesis': No module named 'hypothesis'
============================== 1 skipped in 0.11s ==============================
```

Result: **1 skipped** (exit code 5; `hypothesis` is not installed in `/home/baku/Projects/new-llm/tmt3/.venv-gpu-torch`).
