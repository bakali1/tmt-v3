# Fuzz & AST Mutation Testing Report — Round 5 (2026-12-29)

- **Branch**: `wip/swarm-s3-08b-mutants-r5`
- **Base**: `origin/wip/swarm-s3-refill-core-train` (`e46d20bed752c6c01a3e2778336c94b25cb2ef44`)
- **Host / Device**: `rima`, CPU-only (`CUDA_VISIBLE_DEVICES=""`)
- **Python**: `/home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python` (`PYTHONPATH=src:tools:tests`)
- **Modules tested** (`15` AST mutants each, `60` total):
  - `src/tmt3/core/decode.py`
  - `src/tmt3/store/slot_store.py`
  - `src/tmt3/formats/lifelog.py`
  - `src/tmt3/moe/sleep.py`
- **Hardening suite**: `tests/test_mutation_hardening_r5.py`
- **Source integrity**: `src/` remained **100% untouched** (`git diff -- src/` is empty).

## Runner Mapping Additions

Four minimal `DEFAULT_MODULE_TESTS` mappings were added in `tools/run_ast_mutants.py`:

| Module | Existing test suite mapped |
| --- | --- |
| `src/tmt3/core/decode.py` | `tests/test_decode.py` |
| `src/tmt3/store/slot_store.py` | `tests/test_slot_store.py` |
| `src/tmt3/formats/lifelog.py` | `tests/test_formats.py` |
| `src/tmt3/moe/sleep.py` | `tests/test_phase4b_moe.py` |

The existing `extra_tests + DEFAULT_MODULE_TESTS` ordering and `MetaPathFinder`
shadowing sanity check were kept unchanged. Post-hardening runs placed the fast
`tests/test_mutation_hardening_r5.py` suite first, so mutants fail fast before
the slower default suites.

## Exact Per-Module Mutation Results

Artifacts: `/tmp/tmt3_mutants_r5_baseline.json` (baseline) and
`/tmp/tmt3_mutants_r5_after.json` (post-hardening, `--timeout 45`). All runs
reported `invalid=0` and `syntax_error=0`.

| Module | Total | Base Killed | Base Survived | Base Timeout | Syntax Err | Invalid | Baseline Kill Rate | After Killed | After Survived | After Timeout | Post-Hardening Kill Rate | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `src/tmt3/core/decode.py` | 15 | 12 | 3 | 0 | 0 | 0 | 80.00% (`12/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +3 (+20.00 pp) |
| `src/tmt3/store/slot_store.py` | 15 | 13 | 2 | 0 | 0 | 0 | 86.67% (`13/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +2 (+13.33 pp) |
| `src/tmt3/formats/lifelog.py` | 15 | 8 | 7 | 0 | 0 | 0 | 53.33% (`8/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +7 (+46.67 pp) |
| `src/tmt3/moe/sleep.py` | 15 | 12 | 0 | 3 | 0 | 0 | 80.00% (`12/15`) | 15 | 0 | 0 | 100.00% (`15/15`) | +3 (+20.00 pp) |
| **Total** | **60** | **45** | **12** | **3** | **0** | **0** | **75.00% (`45/60`)** | **60** | **0** | **0** | **100.00% (`60/60`)** | **+15 (+25.00 pp)** |

## Survivor Classification

- **Post-hardening survivors**: `0` (`0` equivalent, `0` unreachable, `0` uncovered/timeout).
- **Baseline survivors (`12`) and timeouts (`3`)**: all `15` were **uncovered**
  by the existing suites (not equivalent or unreachable), and all `15` were
  killed cleanly by `tests/test_mutation_hardening_r5.py` within `--timeout 45`:
  - `src/tmt3/core/decode.py` (`3` uncovered): `L64 guard_invert`,
    `L64 unary_not_drop` (missing `TMT_TORCH_SITE` fallback branches not tested);
    `L96 guard_invert` (`_inference_mode` with `torch is None` not tested).
  - `src/tmt3/store/slot_store.py` (`2` uncovered): `L82 bool_or_to_and`
    (shape validation with only one invalid axis not tested);
    `L103 bool_const_flip` (assistant-unverified T1 retrieval exclusion untested
    at the predicate level).
  - `src/tmt3/formats/lifelog.py` (`7` uncovered): `L113 bool_or_to_and`,
    `L113 int_plus_one` (x2), `L113 cmp_eq_to_neq`, `L114 arith_add_to_sub`
    (`count_core_tokens` word/underscore/byte-ceil edges); `L121 bool_or_to_and`
    and `L128 bool_or_to_and` (`_check_int` / `_check_float` bool and
    non-number rejection).
  - `src/tmt3/moe/sleep.py` (`3` baseline timeouts): `L42 arith_add_to_sub`
    (`_trust_tier_counts` not asserted), `L62 bool_or_to_and` and
    `L93 bool_or_to_and` (invalid `slot_id` / `max_slots` type rejection not
    directly tested; full `tests/test_phase4b_moe.py` also stalled past the
    per-mutant timeout on its slow CLI smoke test). The focused Round-5 suite
    kills all three in under a second.

## Cumulative Rounds 1–5 Summary

| Round | Modules | Baseline | Post-Hardening | Delta |
| --- | ---: | ---: | ---: | ---: |
| Round 1 | 4 | 45/60 (75.00%) | 59/60 (98.33%) | +14 (+23.33 pp) |
| Round 2 | 4 | 25/60 (41.67%) | 54/60 (90.00%) | +29 (+48.33 pp) |
| Round 3 | 4 | 47/60 (78.33%) | 60/60 (100.00%) | +13 (+21.67 pp) |
| Round 4 | 4 | 36/60 (60.00%) | 60/60 (100.00%) | +24 (+40.00 pp) |
| Round 5 | 4 | 45/60 (75.00%) | 60/60 (100.00%) | +15 (+25.00 pp) |
| **Cumulative (R1–R5)** | **20** | **198/300 (66.00%)** | **293/300 (97.67%)** | **+95 (+31.67 pp)** |

## Pytest Verification on `rima` CPU

### `tests/test_mutation_hardening_r5.py`

```text
..............                                                           [100%]
14 passed in 5.06s
```

Result: **14 passed** (exit code 0), run with `CUDA_VISIBLE_DEVICES=""` and
`PYTHONPATH=src:tools:tests`.

### `tests/test_fuzz_decode_store_sleep.py` (from `origin/wip/swarm-s3-08a-fuzz-r5`)

Fetched via `git show origin/wip/swarm-s3-08a-fuzz-r5:tests/test_fuzz_decode_store_sleep.py > /tmp/test_fuzz_decode_store_sleep.py`
and executed unmodified with `pytest -q -rs`:

```text
SKIPPED [1] test_fuzz_decode_store_sleep.py:26: could not import 'hypothesis': No module named 'hypothesis'
1 skipped in 1.08s
```

Result: **1 skipped** (`hypothesis` is not installed in
`/home/baku/Projects/new-llm/tmt3/.venv-gpu-torch`); the Round-5 hardening
suite above covers the CPU-only verification.
